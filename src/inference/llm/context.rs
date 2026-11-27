use crate::ffi::*;

pub struct Shifting {
    pub ctx: *mut llama_context,
    pub can_shift: bool,
    pub n_keep: i32,
    pub n_discard: i32,
    pub add_bos_token: bool,
    pub n_ctx_used: llama_pos,
    pub n_tokens: i32,
    pub n_ctx: u32,
}

impl Default for Shifting {
    fn default() -> Self {
        Self {
            ctx: std::ptr::null_mut(),
            can_shift: false,
            n_keep: 0,
            n_discard: 0,
            add_bos_token: false,
            n_ctx_used: 0,
            n_tokens: 0,
            n_ctx: 0,
        }
    }
}

// FIXME: I think we have lose some perf implementing context shifting.
// I am not sure about that but I need to
// check it after implementing speculative decoding.
impl Shifting {
    pub fn new(ctx: *mut llama_context) -> Self {
        Self {
            ctx: ctx,
            can_shift: unsafe { llama_memory_can_shift(llama_get_memory(ctx)) },
            n_keep: 0,
            n_discard: 0,
            add_bos_token: unsafe {
                llama_vocab_get_add_bos(llama_model_get_vocab(llama_get_model(ctx)))
            },
            n_ctx_used: 0,
            n_tokens: 0,
            n_ctx: unsafe { llama_n_ctx(ctx) },
        }
    }

    // NOTE: Implement llama-server context shifting code.
    // https://github.com/ggml-org/llama.cpp/blob/master/tools/server/server-context.cpp
    pub fn ctx_shift(&mut self) -> bool {
        let mem: llama_memory_t = unsafe { llama_get_memory(self.ctx) };

        // Shift context
        let mut n_keep: i32 = if self.n_keep < 0 {
            self.n_tokens
        } else {
            self.n_keep
        };

        if self.add_bos_token {
            n_keep += 1;
        }

        n_keep = (self.n_ctx as i32 - 4).min(n_keep);

        let n_left: i32 = self.n_ctx_used - n_keep;
        let mut n_discard: i32 = if self.n_discard != 0 {
            self.n_discard
        } else {
            n_left / 2
        };

        n_discard = n_discard.clamp(0, (n_left - 1).max(0));

        eprintln!(
            "slot context shift, n_keep = {}, n_left = {}, n_discard = {}",
            n_keep, n_left, n_discard
        );

        unsafe {
            llama_memory_seq_rm(mem, 0, n_keep, n_keep + n_discard);
            llama_memory_seq_add(mem, 0, n_keep + n_discard, self.n_ctx_used, -n_discard);
        }

        self.n_ctx_used -= n_discard;

        return true;
    }
}
