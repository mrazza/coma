//! Standalone Model Context Protocol (MCP) client and tool adapter module.

const std = @import("std");

pub const protocol = @import("protocol.zig");
pub const schema = @import("schema.zig");
pub const Transport = @import("Transport.zig");
pub const StdioTransport = @import("StdioTransport.zig");
pub const HttpTransport = @import("HttpTransport.zig");
pub const Client = @import("Client.zig");
pub const testing = @import("testing/root.zig");

test {
    std.testing.refAllDecls(@This());
    std.testing.refAllDecls(@import("testing/root.zig"));
}
