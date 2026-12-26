use std::os::raw::c_char;

// struct ToolArg {
//     type: String,  // always "object"
//     name: String,
//     desc: String,
//     enum: Option<Vec<String>>,
// }

// struct ToolDef {
//     type: String,                   // Always "function"
//     name: String,                   // Tool name
//     desc: String,                   // Tool description
//     func: String,                   // Function name to call
//     args: HashMap<String, ToolArg>, // Arguments to pass to the function
// }

// FIXME: This function checks if a model supports tool calling.
// We are using a workaround by checking if the "tool" string is
// present in the template.
// We are doing this workaround because we cannot use the
// common_chat_templates_get_caps fucntion.
pub fn supports_tool(tmpl: *const c_char) -> bool {
    // let caps = unsafe { common_chat_templates_get_caps(tmpl) };
    // return caps["supports_tools"] && caps["supports_tool_calls"];

    let tmpl_str = unsafe { std::ffi::CStr::from_ptr(tmpl) };
    let supports_tools = !tmpl_str.is_empty() && tmpl_str.to_str().unwrap_or("").contains("tool");
    return supports_tools;
}
