# frozen_string_literal: true

require_relative "test_helper"
require "fileutils"

# The safetensors format, as `Torobi::ModelFiles` reads and writes it.
#
# Nothing here needs the engine: the format layer is in the pure-Ruby
# half of the library precisely so that a file can be read by something
# that has no model to run (tools/inventory.rb is one). The tensors are
# small and made here; what is pinned is the format -- the header's
# shape, the offsets, the padding -- and that what is written is what is
# read back, dtype by dtype, with no policy applied on the way: refusing
# or widening a dtype is a caller's business, not the format's.
class ModelFilesTest < Minitest::Test
  Safetensors = Torobi::ModelFiles::Safetensors

  def setup
    @dir = Dir.mktmpdir
    @path = File.join(@dir, "model.safetensors")
  end

  def teardown
    FileUtils.remove_entry(@dir)
  end

  def tensors
    { "a.weight" => ["F32", [2, 2], [1.0, 2.0, 3.0, 4.0].pack("f*")],
      "b.bias" => ["BF16", [3], [0x3c00, 0x4000, 0x4040].pack("S<*")],
      "scalar" => ["F32", [], [5.0].pack("f")] }
  end

  def test_write_then_read_is_the_same_tensors
    Safetensors.write(@path, tensors, metadata: { "format" => "pt" })

    assert_equal tensors, Safetensors.read(@path)
  end

  def test_the_header_names_every_tensor_and_the_metadata
    Safetensors.write(@path, tensors, metadata: { "format" => "pt" })

    header = Safetensors.read_header(@path)

    assert_equal({ "format" => "pt" }, header["__metadata__"])
    assert_equal %w[a.weight b.bias scalar], header.except("__metadata__").keys.sort
    assert_equal({ "dtype" => "BF16", "shape" => [3], "data_offsets" => [16, 22] },
                 header["b.bias"])
  end

  def test_a_header_written_without_metadata_has_none
    Safetensors.write(@path, tensors)

    refute Safetensors.read_header(@path).key?("__metadata__")
  end

  def test_the_header_length_is_a_multiple_of_eight
    Safetensors.write(@path, tensors)

    length = File.binread(@path).byteslice(0, 8).unpack1("Q<")

    assert_equal 0, length % 8
  end

  # The Hub form: a range fetch returns the head of the file, and the
  # header is parsed out of those bytes without the file existing here.
  def test_parse_header_reads_the_head_of_a_file
    Safetensors.write(@path, tensors, metadata: { "format" => "pt" })
    bytes = File.binread(@path)
    head = bytes.byteslice(0, 8 + bytes.byteslice(0, 8).unpack1("Q<"))

    assert_equal Safetensors.read_header(@path), Safetensors.parse_header(head)
  end

  def test_parse_header_refuses_a_truncated_head
    assert_raises(ArgumentError) { Safetensors.parse_header([100].pack("Q<")) }
    assert_raises(ArgumentError) { Safetensors.parse_header("") }
  end

  def test_read_header_refuses_a_file_shorter_than_its_length
    File.binwrite(@path, "abc")

    assert_raises(ArgumentError) { Safetensors.read_header(@path) }
  end
end
