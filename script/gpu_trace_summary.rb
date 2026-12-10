#!/usr/bin/env ruby
# frozen_string_literal: true

# Sums a `TOROBI_WGPU_TRACE=gpu` log by kernel: milliseconds, share and
# dispatch count, largest first. An elementwise kernel is named by the hash
# of its body, so two of them are told apart but not read.
#
#   ruby script/gpu_trace_summary.rb <trace.txt> [rows]

path, rows = ARGV
abort "usage: gpu_trace_summary.rb <trace.txt> [rows]" unless path

totals = Hash.new { |h, k| h[k] = [0.0, 0] }
all = 0.0
File.foreach(path) do |line|
  next unless line =~ /^wgpu:\s+([\d.]+) ms\s+(\d+) MB (.+?) \d+x\d+x\d+ meta/

  ms = Regexp.last_match(1).to_f
  parts = Regexp.last_match(3).split("|")
  key = parts[0] == "ew" ? "ew #{parts[3]} #{parts[1]}" : Regexp.last_match(3)[0, 60]
  totals[key][0] += ms
  totals[key][1] += 1
  all += ms
end

puts format("total %.0f ms, %d dispatches", all, totals.values.sum { |t| t[1] })
totals.sort_by { |_, t| -t[0] }.first(Integer(rows || 20)).each do |key, (ms, n)|
  puts format("%8.1f ms %5.1f%% %6d  %s", ms, 100 * ms / all, n, key)
end
