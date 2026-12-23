//! Standalone Model Context Protocol (MCP) client and tool adapter module.

const std = @import("std");

pub const protocol = @import("protocol.zig");
pub const schema = @import("schema.zig");

test {
    std.testing.refAllDecls(@This());
}
