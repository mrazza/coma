//! An I/O reader implementation for testing that blocks until `stop` is called
//! or the underlying I/O context is canceled.

const std = @import("std");
const Io = std.Io;

const BlockingReader = @This();

reader: Io.Reader,
io: Io,
started_event: Io.Event = .unset,
stop_event: Io.Event = .unset,

pub fn init(io: Io, buf: []u8) BlockingReader {
    return .{
        .reader = .{
            .vtable = &vtable,
            .buffer = buf,
            .seek = 0,
            .end = 0,
        },
        .io = io,
    };
}

/// Returns true if the reader stream callback has been entered.
pub fn isStarted(self: *const BlockingReader) bool {
    return self.started_event.isSet();
}

/// Blocks until the stream callback is entered.
pub fn waitUntilStarted(self: *BlockingReader) void {
    self.started_event.waitUncancelable(self.io);
}

/// Signals the reader stream to stop blocking and exit.
pub fn stop(self: *BlockingReader) void {
    self.stop_event.set(self.io);
}

const vtable: Io.Reader.VTable = .{
    .stream = stream,
};

fn stream(r: *Io.Reader, w: *Io.Writer, limit: Io.Limit) Io.Reader.StreamError!usize {
    _ = w;
    _ = limit;
    const self: *BlockingReader = @fieldParentPtr("reader", r);
    self.started_event.set(self.io);
    self.stop_event.wait(self.io) catch return error.ReadFailed;
    return error.EndOfStream;
}
