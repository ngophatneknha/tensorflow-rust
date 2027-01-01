//! Byte-level byte pair encoding. Merge ranks are the portable vocabulary.
use crate::sequence::invalid;
use std::collections::{HashMap, HashSet};
use tf_core::Result;

#[derive(Clone, Debug)]
pub struct BpeTokenizer {
    merges: Vec<[usize; 2]>,
    tokens: Vec<Vec<u8>>,
}

const FIRST: usize = 259;
const LIMIT: usize = 256;

// Keep single leading spaces with the next word, preserving every byte.
// Never join across line breaks or merge a whole sentence into one token.
fn pieces(s: &str) -> impl Iterator<Item = &str> {
    let mut rest = s;
    std::iter::from_fn(move || {
        let first = rest.chars().next()?;
        let leading = usize::from(first == ' ' && rest[1..].starts_with(char::is_alphanumeric));
        let n = if leading != 0 || first.is_alphanumeric() {
            leading
                + rest[leading..]
                    .chars()
                    .take_while(|c| c.is_alphanumeric())
                    .map(char::len_utf8)
                    .sum::<usize>()
        } else {
            first.len_utf8()
        };
        let (piece, tail) = rest.split_at(n);
        rest = tail;
        Some(piece)
    })
}

fn merge(ids: &mut Vec<usize>, pair: [usize; 2], id: usize) {
    let (mut read, mut write) = (0, 0);
    while read < ids.len() {
        if ids.get(read..read + 2) == Some(&pair[..]) {
            ids[write] = id;
            read += 2;
        } else {
            ids[write] = ids[read];
            read += 1;
        }
        write += 1;
    }
    ids.truncate(write);
}

impl BpeTokenizer {
    pub const BOS: usize = 256;
    pub const EOS: usize = 257;
    pub const PAD: usize = 258;

    /// Count adjacent pairs within pieces, breaking ties by the lowest ID pair.
    pub fn train(text: &str, max_merges: usize, min_frequency: usize) -> Result<Self> {
        if min_frequency == 0 {
            return Err(invalid("min_frequency must be positive"));
        }
        let mut counts = HashMap::new();
        for piece in pieces(text) {
            *counts.entry(piece).or_insert(0usize) += 1;
        }
        let mut words: Vec<_> = counts
            .into_iter()
            .map(|(s, n)| (s.bytes().map(usize::from).collect::<Vec<_>>(), n))
            .collect();
        let mut bpe = Self::from_merges(vec![])?;
        for _ in 0..max_merges {
            let mut freq = HashMap::new();
            for (word, n) in &words {
                for p in word.windows(2) {
                    if bpe.tokens[p[0]].len() + bpe.tokens[p[1]].len() <= LIMIT {
                        *freq.entry([p[0], p[1]]).or_insert(0usize) += n;
                    }
                }
            }
            let Some((pair, _)) = freq
                .into_iter()
                .filter(|(_, n)| *n >= min_frequency)
                .max_by_key(|&(p, n)| (n, std::cmp::Reverse(p)))
            else {
                break;
            };
            let id = bpe.vocab_size();
            bpe.push(pair)?;
            for (word, _) in &mut words {
                merge(word, pair, id);
            }
        }
        Ok(bpe)
    }
    fn push(&mut self, [a, b]: [usize; 2]) -> Result<()> {
        let left = self.token_bytes(a)?;
        let right = self.token_bytes(b)?;
        if left.len() + right.len() > LIMIT {
            return Err(invalid("BPE token exceeds 256 bytes"));
        }
        self.tokens.push([left, right].concat());
        self.merges.push([a, b]);
        Ok(())
    }
    pub fn from_merges(merges: Vec<[usize; 2]>) -> Result<Self> {
        let mut tokens: Vec<_> = (0..=255).map(|b| vec![b]).collect();
        tokens.resize(FIRST, Vec::new());
        let mut seen = HashSet::new();
        let mut bpe = Self {
            merges: vec![],
            tokens,
        };
        for p in merges {
            if !seen.insert(p) {
                return Err(invalid("duplicate BPE merge"));
            }
            bpe.push(p)?;
        }
        Ok(bpe)
    }
    pub fn merges(&self) -> &[[usize; 2]] {
        &self.merges
    }
    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }
    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut result = vec![];
        let mut cache = HashMap::new();
        for piece in pieces(text) {
            let encoded = cache.entry(piece).or_insert_with(|| {
                let mut ids: Vec<_> = piece.bytes().map(usize::from).collect();
                for (rank, &p) in self.merges.iter().enumerate() {
                    if ids.len() < 2 {
                        break;
                    }
                    merge(&mut ids, p, FIRST + rank);
                }
                ids
            });
            result.extend_from_slice(encoded);
        }
        result
    }
    pub fn token_bytes(&self, id: usize) -> Result<&[u8]> {
        self.tokens
            .get(id)
            .filter(|v| !v.is_empty())
            .map(Vec::as_slice)
            .ok_or_else(|| invalid("expected an ordinary BPE token"))
    }
    /// Decode strictly, skipping the three control IDs. A byte fragment can be incomplete.
    pub fn decode(&self, ids: &[usize]) -> Result<String> {
        let mut bytes = vec![];
        for &id in ids {
            if !matches!(id, Self::BOS | Self::EOS | Self::PAD) {
                bytes.extend_from_slice(self.token_bytes(id)?);
            }
        }
        String::from_utf8(bytes).map_err(|_| invalid("invalid or incomplete UTF-8 token sequence"))
    }
}
