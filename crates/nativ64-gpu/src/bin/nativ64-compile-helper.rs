//! Out-of-process compile helper: reads one compile request on stdin, compiles the module
//! on its own `VkDevice`, writes the pipeline cache blob on stdout. See
//! `nativ64_gpu::compile_helper`.

fn main() -> std::process::ExitCode {
    std::process::ExitCode::from(nativ64_gpu::compile_helper::main() as u8)
}
