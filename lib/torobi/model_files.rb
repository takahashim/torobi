# frozen_string_literal: true

require "json"

module Torobi
  # The files a model travels in, read and written as files.
  #
  # This is the layer under everything that opens a checkpoint: the
  # adapter file, the export that is read back before it is returned, the
  # quantization read from a directory, the inventory a tool records. Each
  # of those used to read a safetensors header where it stood, in its own
  # words; the format is one thing, so it is said once, here.
  #
  # What this layer holds is the format and nothing else. It returns a
  # tensor as the file holds it -- a dtype, a shape and the bytes -- and it
  # does not turn bytes into numbers, does not know what a `TensorData`
  # is, and never touches the engine. What a dtype *means* is the
  # caller's policy, and the policies differ: an adapter widens F16 and
  # BF16 to F32 on the way in and refuses the rest, an adapter the engine
  # wrote is F32 only, an inventory wants names and shapes and no bytes
  # at all. Those refusals stay where they are; what is shared is the
  # reading they all start from.
  #
  # It is in the pure-Ruby half of the library for the same reason: a
  # tool that only records what a checkpoint holds (tools/inventory.rb)
  # has no engine to load, and should not need one to read a header.
  module ModelFiles
    # A safetensors file: eight bytes of little-endian header length, that
    # many bytes of JSON, then the tensors' bytes back to back. The JSON
    # names each tensor with its dtype, its shape and the range of the
    # data section it occupies; a `__metadata__` entry may ride along and
    # is not a tensor.
    class Safetensors
      class << self
        # The header of the file at `path`, as the JSON parses: every
        # entry, `__metadata__` included. Reading it costs the header's
        # bytes, not the file's, which is the whole point of asking.
        def read_header(path)
          File.open(path, "rb") { |io| JSON.parse(io.read(header_length(io, path))) }
        end

        # The header in bytes that start with the eight of length, as a
        # range fetch of a file's head returns them (tools/inventory.rb
        # reads a published checkpoint's header off the Hub this way, at
        # a few tens of kilobytes rather than the gigabytes underneath).
        def parse_header(bytes)
          length = bytes.byteslice(0, 8).to_s.unpack1("Q<")
          if length.nil? || bytes.bytesize < 8 + length
            raise ArgumentError,
                  "not safetensors bytes: a header of #{length.inspect} bytes " \
                  "in #{bytes.bytesize} bytes of head"
          end

          JSON.parse(bytes.byteslice(8, length))
        end

        # Every tensor in the file at `path`, as the file holds it:
        # `{ name => [dtype, shape, bytes] }`. No dtype is refused and
        # none is converted; that is the caller's policy (see above).
        def read(path)
          File.open(path, "rb") do |io|
            header = JSON.parse(io.read(header_length(io, path)))
            base = io.pos
            header.except("__metadata__").to_h do |name, entry|
              from, to = entry.fetch("data_offsets")
              io.seek(base + from)
              [name, [entry.fetch("dtype"), entry.fetch("shape"), io.read(to - from)]]
            end
          end
        end

        # Writes `tensors` (`{ name => [dtype, shape, bytes] }`) to
        # `path`, with `metadata` as the `__metadata__` entry when one is
        # given. The header is padded with spaces to a multiple of eight
        # bytes, as the writers this is read by (PEFT's among them) write
        # it.
        def write(path, tensors, metadata: nil)
          offset = 0
          header = tensors.to_h do |name, (dtype, shape, bytes)|
            entry = { "dtype" => dtype, "shape" => shape,
                      "data_offsets" => [offset, offset + bytes.bytesize] }
            offset += bytes.bytesize
            [name, entry]
          end
          header = { "__metadata__" => metadata }.merge(header) if metadata
          json = JSON.generate(header)
          json += " " * ((8 - (json.bytesize % 8)) % 8)
          File.binwrite(path, [json.bytesize].pack("Q<") + json + tensors.values.map(&:last).join)
        end

        private

        # The eight bytes at the head of an open file, as a length. The
        # file is rewound past them by the read itself; what this adds to
        # the reading every caller used to do is refusing a file too
        # short to hold them, rather than failing inside `unpack1`.
        def header_length(io, path)
          first = io.read(8)
          if first.nil? || first.bytesize < 8
            raise ArgumentError, "#{path}: not a safetensors file (shorter than its header length)"
          end

          first.unpack1("Q<")
        end
      end
    end
  end
end
