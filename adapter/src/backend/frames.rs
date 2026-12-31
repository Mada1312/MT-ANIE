use super::*;
use std::fmt::Write;

pub(super) struct Ack<'a> {
    pub field: &'static str,
    pub model_id: &'a str,
    pub op_id: &'a str,
    pub artifact: Option<&'a Path>,
    pub started: Instant,
}
impl Ack<'_> {
    pub fn valid_fields(&self, value: &Value) -> bool {
        let Some(fields) = value.as_object() else {
            return false;
        };
        fields.iter().all(|(k, v)| match k.as_str() {
            "artifact_path" => self
                .artifact
                .and_then(Path::to_str)
                .is_some_and(|p| Some(p) == v.as_str()),
            "model_id" | "op_id" => true,
            "error" => {
                value.get(self.field).and_then(Value::as_bool) == Some(false)
                    && v.as_str().is_some()
            }
            other => other == self.field,
        })
    }
}

// Encode prompts directly into the wire buffer, without a JSON Value per token.
pub(super) fn generate_line(req: &GenerateRequest, stopped: &dyn Fn() -> bool) -> Option<String> {
    let mut line = json::serialize(&json::obj(vec![
        ("request_id", Value::String(req.request_id.clone())),
        ("model_id", Value::String(req.model_id.clone())),
        ("max_new_tokens", Value::UInt(req.max_new_tokens as u64)),
        (
            "stop_token_ids",
            Value::Array(
                req.stop_token_ids
                    .iter()
                    .map(|&t| Value::UInt(t as u64))
                    .collect(),
            ),
        ),
        ("temperature", Value::Float(req.sampling.temperature as f64)),
        ("top_k", Value::UInt(req.sampling.top_k as u64)),
        ("top_p", Value::Float(req.sampling.top_p as f64)),
        ("seed", Value::UInt(req.sampling.seed)),
        ("greedy", Value::Bool(req.sampling.greedy)),
    ]));
    line.pop();
    line.push_str(",\"prompt_token_ids\":[");
    append_tokens(&mut line, &req.prompt_token_ids, stopped)?;
    line.push_str("]}");
    Some(line)
}
fn append_tokens(line: &mut String, tokens: &[u32], stopped: &dyn Fn() -> bool) -> Option<()> {
    for (i, token) in tokens.iter().enumerate() {
        if i % 1024 == 0 && stopped() {
            return None;
        }
        if i != 0 {
            line.push(',');
        }
        write!(line, "{token}").expect("writing to String");
    }
    Some(())
}
