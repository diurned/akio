use crate::ffi::*;

pub struct Shifting {
    pub ctx: *mut llama_context,
    pub can_shift: bool,
    pub n_keep: u32,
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
            n_ctx_used: 0,
            n_tokens: 0,
            n_ctx: unsafe { llama_n_ctx(ctx) },
        }
    }

    pub fn shift_ctx(&mut self) -> bool {
        // discard half of the tokens after n_keep, or more if the batch needs it
        // (n_discard < n_left is guaranteed by the check above)
        let mem: llama_memory_t = unsafe { llama_get_memory(self.ctx) };
        let n_left: i32 = self.n_ctx_used - self.n_keep as i32;
        let n_discard: i32 = (n_left / 2).max(self.n_ctx_used + self.n_tokens - self.n_ctx as i32);

        if !unsafe {
            llama_memory_seq_rm(mem, 0, self.n_keep as i32, self.n_keep as i32 + n_discard)
        } {
            // GGML_ABORT("failed to remove tokens from the context\n");
            unsafe {
                ggml_abort(
                    c"context.rs".as_ptr(),
                    line!() as i32,
                    c"failed to remove tokens from the context\n".as_ptr(),
                )
            };
            return false;
        }
        unsafe {
            llama_memory_seq_add(
                mem,
                0,
                self.n_keep as i32 + n_discard,
                self.n_ctx_used as i32,
                -n_discard,
            )
        };
        self.n_ctx_used -= n_discard;
        return true;
    }
}
