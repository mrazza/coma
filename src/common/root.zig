const std = @import("std");

pub const TempFileTracker = @import("TempFileTracker.zig");

test {
    std.testing.refAllDecls(@This());
}
