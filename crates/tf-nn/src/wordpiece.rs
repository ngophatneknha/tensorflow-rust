//! Greedy WordPiece segmentation against an existing, ordered vocabulary.
use crate::sequence::invalid;
use std::collections::HashMap;
use tf_core::Result;

#[derive(Clone, Debug)]
pub struct WordPieceTokenizer {
    first: HashMap<String, usize>,
    continuation: HashMap<String, usize>,
    unknown: usize,
}
impl WordPieceTokenizer {
    /// IDs follow vocabulary order. Continuations use the "##" prefix.
    pub fn new(vocab: &[&str]) -> Result<Self> {
        let mut first = HashMap::new();
        let mut continuation = HashMap::new();
        for (i, &token) in vocab.iter().enumerate() {
            let (map, part) = match token.strip_prefix("##") {
                Some(s) => (&mut continuation, s),
                None => (&mut first, token),
            };
            if part.is_empty()
                || part.contains(char::is_whitespace)
                || map.insert(part.to_owned(), i).is_some()
            {
                return Err(invalid("invalid or duplicate WordPiece"));
            }
        }
        let unknown = *first.get("[UNK]").ok_or_else(|| invalid("missing [UNK]"))?;
        Ok(Self {
            first,
            continuation,
            unknown,
        })
    }
    /// Case-sensitive, whitespace-delimited words. A failed match or a word
    /// longer than 100 Unicode scalar values emits a single `[UNK]`.
    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut ids = vec![];
        for word in text.split_whitespace() {
            if word.chars().take(101).count() > 100 {
                ids.push(self.unknown);
                continue;
            }
            let start = ids.len();
            let mut rest = word;
            while !rest.is_empty() {
                let map = if ids.len() == start {
                    &self.first
                } else {
                    &self.continuation
                };
                let found = rest.char_indices().rev().find_map(|(i, c)| {
                    let end = i + c.len_utf8();
                    map.get(&rest[..end]).map(|&id| (id, end))
                });
                if let Some((id, end)) = found {
                    ids.push(id);
                    rest = &rest[end..];
                } else {
                    ids.truncate(start);
                    ids.push(self.unknown);
                    break;
                }
            }
        }
        ids
    }
}
