//! Windows: the command's tree is a Job Object that kills everything in it
//! when its last handle closes.
//!
//! The one place `unsafe` is needed is the Win32 calls; each block says why
//! it is sound.
#![allow(unsafe_code)]

use std::io;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::path::{Component, PathBuf, Prefix};

use tokio::process::{Child, Command};
use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
use windows_sys::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
};
use windows_sys::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
    SetInformationJobObject, TerminateJobObject,
};
use windows_sys::Win32::System::Threading::{
    CREATE_SUSPENDED, OpenThread, ResumeThread, THREAD_SUSPEND_RESUME,
};

use super::{Os, ProcessTree};

/// The Windows implementation of [`Os`].
pub(crate) struct Windows;

impl Os for Windows {
    type Tree = Job;

    const GRACEFUL_TERMINATE: bool = false;

    const INHERITED_ENV: &'static [&'static str] =
        &["PATH", "USERPROFILE", "LANG", "SYSTEMROOT", "TEMP", "TMP"];

    fn prepare(cmd: &mut Command) {
        // Started suspended, so it cannot start a process of its own before
        // `attach` has put it in the job.
        cmd.creation_flags(CREATE_SUSPENDED);
    }

    fn attach(child: &Child) -> io::Result<Job> {
        let pid = child
            .id()
            .ok_or_else(|| io::Error::other("the child has already been reaped"))?;
        let process = child
            .raw_handle()
            .ok_or_else(|| io::Error::other("the child has already been reaped"))?;

        // SAFETY: both arguments may be null (default security, no name).
        let job = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
        if job.is_null() {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `job` is a valid handle we own and nothing else closes.
        let job = Job(unsafe { OwnedHandle::from_raw_handle(job) });

        // SAFETY: an all-zero JOBOBJECT_EXTENDED_LIMIT_INFORMATION is valid
        // (no limits); it is plain data.
        let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { std::mem::zeroed() };
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        // SAFETY: `info` is the struct this information class expects, and
        // the length passed is its size.
        let ok = unsafe {
            SetInformationJobObject(
                job.0.as_raw_handle(),
                JobObjectExtendedLimitInformation,
                (&raw const info).cast(),
                size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            )
        };
        if ok == 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: both handles are valid: the job above and the child's
        // process handle, which `child` keeps open.
        if unsafe { AssignProcessToJobObject(job.0.as_raw_handle(), process) } == 0 {
            return Err(io::Error::last_os_error());
        }
        resume_threads(pid)?;
        Ok(job)
    }

    /// Drops the `\\?\` prefix that `fs::canonicalize` puts on drive paths:
    /// `cmd.exe` refuses such a working directory and falls back to the
    /// Windows directory. Other verbatim forms (`\\?\UNC\...`) are kept.
    fn simplify_path(path: PathBuf) -> PathBuf {
        let mut components = path.components();
        if let Some(Component::Prefix(prefix)) = components.next()
            && let Prefix::VerbatimDisk(drive) = prefix.kind()
        {
            let mut simple = PathBuf::from(format!("{}:", char::from(drive)));
            simple.extend(components);
            return simple;
        }
        path
    }
}

/// Resumes the threads of a process started with `CREATE_SUSPENDED`. The
/// child's main thread handle is not exposed by std or tokio, so it is found
/// through a snapshot of the system's threads.
fn resume_threads(pid: u32) -> io::Result<()> {
    // SAFETY: no preconditions; the result is checked below.
    let snapshot = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0) };
    if snapshot == INVALID_HANDLE_VALUE {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `snapshot` is a valid handle we own.
    let snapshot = unsafe { OwnedHandle::from_raw_handle(snapshot) };

    // SAFETY: an all-zero THREADENTRY32 is valid plain data; `dwSize` is set
    // as the API requires before use.
    let mut entry: THREADENTRY32 = unsafe { std::mem::zeroed() };
    entry.dwSize = size_of::<THREADENTRY32>() as u32;
    let mut resumed = 0;
    // SAFETY: `snapshot` is valid and `entry` has `dwSize` set.
    let mut more = unsafe { Thread32First(snapshot.as_raw_handle(), &mut entry) } != 0;
    while more {
        if entry.th32OwnerProcessID == pid {
            // SAFETY: no preconditions; the result is checked below.
            let thread = unsafe { OpenThread(THREAD_SUSPEND_RESUME, 0, entry.th32ThreadID) };
            if thread.is_null() {
                return Err(io::Error::last_os_error());
            }
            // SAFETY: `thread` is a valid handle we own.
            let thread = unsafe { OwnedHandle::from_raw_handle(thread) };
            // SAFETY: `thread` is valid and was opened with
            // THREAD_SUSPEND_RESUME.
            if unsafe { ResumeThread(thread.as_raw_handle()) } == u32::MAX {
                return Err(io::Error::last_os_error());
            }
            resumed += 1;
        }
        // SAFETY: as for `Thread32First`.
        more = unsafe { Thread32Next(snapshot.as_raw_handle(), &mut entry) } != 0;
    }
    if resumed == 0 {
        return Err(io::Error::other("found no thread of the child to resume"));
    }
    Ok(())
}

/// The Job Object holding the command's tree.
pub(crate) struct Job(OwnedHandle);

impl ProcessTree for Job {
    fn terminate(&self) -> io::Result<()> {
        self.kill()
    }

    fn kill(&self) -> io::Result<()> {
        // SAFETY: the handle is a valid job we own.
        if unsafe { TerminateJobObject(self.0.as_raw_handle(), 1) } == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
}

impl Drop for Job {
    fn drop(&mut self) {
        // Closing the handle (when the field drops) would kill the tree too,
        // through KILL_ON_JOB_CLOSE; terminating first does not depend on
        // ours being the last handle.
        let _ = self.kill();
    }
}
