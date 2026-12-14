/**
 * Parse a Server-Sent Events body (as produced by the backend) into JSON
 * events. Works with POST requests, unlike EventSource.
 */
export async function* readSse<T = unknown>(
  body: ReadableStream<Uint8Array>,
): AsyncGenerator<T> {
  const reader = body.getReader()
  const decoder = new TextDecoder()
  let buffer = ""
  try {
    while (true) {
      const { value, done } = await reader.read()
      if (done) {
        buffer += decoder.decode()
        break
      }
      buffer += decoder.decode(value, { stream: true })
      let sep: number
      while ((sep = findSeparator(buffer)) >= 0) {
        const raw = buffer.slice(0, sep)
        buffer = buffer.slice(sep).replace(/^(\r?\n){2}/, "")
        const event = parseEvent<T>(raw)
        if (event !== undefined) yield event
      }
    }
    const tail = parseEvent<T>(buffer)
    if (tail !== undefined) yield tail
  } finally {
    reader.releaseLock()
  }
}

function findSeparator(buffer: string): number {
  const a = buffer.indexOf("\n\n")
  const b = buffer.indexOf("\r\n\r\n")
  if (a < 0) return b
  if (b < 0) return a
  return Math.min(a, b)
}

export function parseEvent<T>(raw: string): T | undefined {
  const data = raw
    .split(/\r?\n/)
    .filter((line) => line.startsWith("data:"))
    .map((line) => line.slice(5).replace(/^ /, ""))
    .join("\n")
  if (!data) return undefined
  return JSON.parse(data) as T
}
