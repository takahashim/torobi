#!/usr/bin/env ruby
# frozen_string_literal: true

# Writes licenses/rust-<gem platform>.txt: the notices of every Rust crate
# a platform gem's extension is compiled from (licenses/README.md).
#
# Usage: ruby script/rust_notices.rb [--check]
#
# Which crates: the normal dependencies of the extension crate
# (ext/torobi), with the backend feature and the target of each gem, as
# `cargo tree` resolves them from Cargo.lock. Build-time dependencies
# (bindgen, cc and the like) produce no code in the binary and are left
# out; proc-macro crates are kept, which costs a few pages and settles no
# argument either way.
#
# Which text: a crate's own licence files, from the source cargo has
# fetched. Where MIT is one of the choices the crate offers, Torobi takes
# MIT and carries that text (as licenses/mlx-rs.txt does); otherwise the
# first licence named, and every clause an AND adds. A NOTICE file is
# always carried. A crate whose package has no file for the licence it
# names (a few publish without one) gets the licence's standard text with
# the authors its Cargo.toml names, and says so; for a licence with no
# standard text here, the crate is reported and the run fails, as --check
# does on a file that is out of date with Cargo.lock.

require "json"
require "open3"

GEMS = {
  "x86_64-linux" => { feature: "wgpu", target: "x86_64-unknown-linux-gnu" },
  "arm64-darwin" => { feature: "mlx", target: "aarch64-apple-darwin" }
}.freeze

# How each licence's file is named in the crates that carry one.
FILES = {
  "MIT" => /\A(LICEN[CS]E|COPYING)[-_.]?MIT/i,
  "Apache-2.0" => /\A(LICEN[CS]E|COPYING)[-_.]?APACHE/i,
  "Zlib" => /\A(LICEN[CS]E|COPYING)[-_.]?ZLIB/i,
  "Unicode-3.0" => /\A(LICEN[CS]E|COPYING)[-_.]?UNICODE/i,
  "BSD-2-Clause" => /\A(LICEN[CS]E|COPYING)[-_.]?BSD/i,
  "BSD-3-Clause" => /\A(LICEN[CS]E|COPYING)[-_.]?BSD/i,
  "ISC" => /\A(LICEN[CS]E|COPYING)[-_.]?ISC/i,
  "Unlicense" => /\AUNLICENSE/i
}.freeze
# A file named only LICENSE (or COPYING) is the licence the crate names,
# when the text says so.
PLAIN = /\A(LICEN[CS]E|COPYING)(\.(md|txt))?\z/i
SAYS = {
  "MIT" => /Permission is hereby granted, free of charge/,
  "Apache-2.0" => /Apache License\s+Version 2\.0/,
  "Zlib" => /This software is provided 'as-is'/,
  "ISC" => %r{Permission to use, copy, modify, and/or distribute},
  "BSD-2-Clause" => /Redistribution and use in source and binary forms/,
  "BSD-3-Clause" => /Redistribution and use in source and binary forms/,
  "Unicode-3.0" => /UNICODE LICENSE/i
}.freeze

# The MIT licence's text, for a crate that names MIT and carries no file.
MIT_TEXT = <<~MIT
  Permission is hereby granted, free of charge, to any person obtaining a copy
  of this software and associated documentation files (the "Software"), to deal
  in the Software without restriction, including without limitation the rights
  to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
  copies of the Software, and to permit persons to whom the Software is
  furnished to do so, subject to the following conditions:

  The above copyright notice and this permission notice shall be included in all
  copies or substantial portions of the Software.

  THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
  IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
  FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
  AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
  LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
  OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
  SOFTWARE.
MIT

# The standard text of `licence` for a crate that carries none: MIT from
# above, Apache-2.0 from the first crate that carries it unchanged (the
# licence has no copyright line of its own; a holder's goes in a NOTICE).
def standard(licence, authors, source)
  case licence
  when "MIT"
    "Copyright (c) #{authors.join(", ")}\n\n#{MIT_TEXT}"
  when "Apache-2.0"
    source.each_value do |dir, *|
      file = texts(dir, "Apache-2.0").first or next
      text = File.read(File.join(dir, file))
      return text.strip if text.start_with?(/\s*Apache License\s+Version 2\.0, January 2004/)
    end
    nil
  end
end

def run(*command)
  out, status = Open3.capture2(*command)
  abort "failed: #{command.join(" ")}" unless status.success?
  out
end

# name@version => source directory, for every package Cargo.lock holds.
def sources
  metadata = JSON.parse(run("cargo", "metadata", "--format-version", "1", "--locked",
                            "--all-features"))
  metadata["packages"].to_h do |p|
    ["#{p["name"]}@#{p["version"]}",
     [File.dirname(p["manifest_path"]), p["license"], p["repository"], p["authors"]]]
  end
end

def crates(feature:, target:)
  run("cargo", "tree", "--locked", "-p", "torobi", "--no-default-features", "--features", feature,
      "-e", "normal", "--target", target, "--prefix", "none", "--format", "{p}")
    .lines.map { |l| l.sub(/ \(\*\)| \(proc-macro\)/, "").strip }
    .reject { |l| l.empty? || l.start_with?("torobi") }
    .map { |l| l.split.first(2).then { |name, v| "#{name}@#{v.delete_prefix("v")}" } }
    .uniq.sort
end

# The licences carried, from an SPDX expression: MIT where it is one of
# the choices, else the first, for each clause an AND joins.
def chosen(expression)
  expression.to_s.tr("/", "|").gsub(" OR ", "|").split(" AND ").map do |clause|
    choices = clause.delete("()").split("|").map(&:strip)
    choices.include?("MIT") ? "MIT" : choices.first
  end
end

def texts(dir, licence)
  files = Dir.children(dir).select { |f| File.file?(File.join(dir, f)) }
  named = files.select { |f| FILES[licence]&.match?(f) }
  return named.sort unless named.empty?

  files.select { |f| PLAIN.match?(f) && SAYS[licence]&.match?(File.read(File.join(dir, f))) }.sort
end

def notices(dir)
  Dir.children(dir).select { |f| f.match?(/\ANOTICE/i) && File.file?(File.join(dir, f)) }.sort
end

def document(platform, gem, source)
  missing = []
  blocks = crates(**gem).map do |key|
    dir, expression, repository, authors = source.fetch(key)
    name, version = key.split("@")
    standards = []
    carried = chosen(expression).flat_map do |licence|
      found = texts(dir, licence)
      if found.empty?
        text = standard(licence, authors, source)
        missing << "#{key} (#{licence})" unless text
        if text
          standards << "--- #{licence}: the package carries no licence file; the standard text, " \
                       "with the authors its Cargo.toml names\n\n#{text.strip}\n"
        end
      end
      found
    end
    files = (carried + notices(dir)).uniq
    body = (files.map do |f|
      "--- #{f}\n\n#{File.read(File.join(dir, f)).strip}\n"
    end + standards).join("\n")
    ["#{name} #{version}", expression, repository, chosen(expression).join(" AND "), body]
  end
  header = <<~HEAD
    Rust crates in the #{platform} platform gem

    The extension in this gem (torobi.#{platform.include?("darwin") ? "bundle" : "so"}) is compiled
    from these crates as well as Torobi's own code, built with the
    `#{gem[:feature]}` backend for #{gem[:target]}. Where a crate offers MIT
    among its licences, Torobi takes MIT, and that is the text carried
    here. Written by script/rust_notices.rb from Cargo.lock; do not edit.

  HEAD
  index = blocks.map do |crate, expression, _, taken|
    format("  %-32s %s%s", crate, expression, expression == taken ? "" : " (taken: #{taken})")
  end
  sections = blocks.map do |crate, expression, repository, _, body|
    "#{"=" * 72}\n#{crate}\n#{repository}\nLicence: #{expression}\n\n#{body}"
  end
  ["#{header}#{index.join("\n")}\n\n#{sections.join("\n")}", missing]
end

check = ARGV.include?("--check")
Dir.chdir(File.expand_path("..", __dir__))
source = sources
failed = false
GEMS.each do |platform, gem|
  path = "licenses/rust-#{platform}.txt"
  text, missing = document(platform, gem, source)
  missing.each { |m| warn "#{path}: no licence file in the package for #{m}" }
  failed ||= !missing.empty?
  if check
    next if File.exist?(path) && File.read(path) == text

    warn "#{path} is out of date with Cargo.lock: run ruby script/rust_notices.rb"
    failed = true
  else
    File.write(path, text)
    puts "#{path}: #{text.scan(/^={72}$/).size} crates"
  end
end
exit(failed ? 1 : 0)
