import { describe, expect, it } from "vitest"

import { parseEvent, readSse } from "@/lib/sse"

function streamOf(chunks: string[]): ReadableStream<Uint8Array> {
  const enc = new TextEncoder()
  return new ReadableStream({
    start(controller) {
      for (const c of chunks) controller.enqueue(enc.encode(c))
      controller.close()
    },
  })
}

async function collect<T>(gen: AsyncGenerator<T>): Promise<T[]> {
  const out: T[] = []
  for await (const v of gen) out.push(v)
  return out
}

describe("readSse", () => {
  it("parses events split across chunks", async () => {
    const events = await collect(
      readSse(streamOf(['data: {"type":"text.delta","de', 'lta":"Hi"}\n\ndata: {"type":"done"}\n', "\n"])),
    )
    expect(events).toEqual([{ type: "text.delta", delta: "Hi" }, { type: "done" }])
  })

  it("handles CRLF separators, multibyte text and a trailing event", async () => {
    const events = await collect(readSse(streamOf(['data: {"a":"é"}\r\n\r\n', 'data: {"b":2}'])))
    expect(events).toEqual([{ a: "é" }, { b: 2 }])
  })

  it("ignores comments and empty blocks", () => {
    expect(parseEvent(": keep-alive")).toBeUndefined()
    expect(parseEvent("")).toBeUndefined()
  })
})
