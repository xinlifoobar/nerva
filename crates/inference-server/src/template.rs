//! Qwen3's ChatML prompt format, in non-thinking mode.
//!
//! Written by hand rather than by evaluating the Jinja template stored with
//! the model: one supported model family does not need a template engine,
//! and a hand-written template is easy to test.

use crate::ir::{Message, Role};

/// Renders `messages` as a Qwen3 prompt that ends where the assistant's reply
/// begins.
///
/// The reply opens with the empty `<think>` block that Qwen3's own template
/// writes when thinking is disabled, so the model answers in plain text. If
/// the last message is from the assistant, it is a prefill: it is written
/// after that block and left open, so generation continues it.
pub fn render(messages: &[Message]) -> String {
    let (history, prefill) = match messages.split_last() {
        Some((last, rest)) if last.role == Role::Assistant => (rest, Some(last)),
        _ => (messages, None),
    };
    let mut out = String::new();
    for m in history {
        let role = match m.role {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
        };
        out.push_str("<|im_start|>");
        out.push_str(role);
        out.push('\n');
        out.push_str(&m.content);
        out.push_str("<|im_end|>\n");
    }
    out.push_str("<|im_start|>assistant\n<think>\n\n</think>\n\n");
    if let Some(m) = prefill {
        out.push_str(&m.content);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msg(role: Role, content: &str) -> Message {
        Message {
            role,
            content: content.into(),
        }
    }

    const REPLY: &str = "<|im_start|>assistant\n<think>\n\n</think>\n\n";

    #[test]
    fn user_only() {
        assert_eq!(
            render(&[msg(Role::User, "Hi")]),
            format!("<|im_start|>user\nHi<|im_end|>\n{REPLY}")
        );
    }

    #[test]
    fn with_system() {
        assert_eq!(
            render(&[msg(Role::System, "Be brief."), msg(Role::User, "Hi")]),
            format!(
                "<|im_start|>system\nBe brief.<|im_end|>\n\
                 <|im_start|>user\nHi<|im_end|>\n{REPLY}"
            )
        );
    }

    #[test]
    fn multi_turn() {
        assert_eq!(
            render(&[
                msg(Role::User, "Hi"),
                msg(Role::Assistant, "Hello."),
                msg(Role::User, "Bye"),
            ]),
            format!(
                "<|im_start|>user\nHi<|im_end|>\n\
                 <|im_start|>assistant\nHello.<|im_end|>\n\
                 <|im_start|>user\nBye<|im_end|>\n{REPLY}"
            )
        );
    }

    #[test]
    fn assistant_prefill_is_left_open() {
        assert_eq!(
            render(&[msg(Role::User, "Count"), msg(Role::Assistant, "1, 2,")]),
            format!("<|im_start|>user\nCount<|im_end|>\n{REPLY}1, 2,")
        );
    }
}
