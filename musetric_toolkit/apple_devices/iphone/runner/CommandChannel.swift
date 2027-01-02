import XCTest

typealias Reply = [String: Any]

@MainActor
final class CommandChannel {
  private let commandURL: URL
  private let resultURL: URL
  private let screenshotURL: URL
  private(set) var lastCommand = Date()

  init() {
    let documents =
      FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first
      ?? URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent("Documents")
    try? FileManager.default.createDirectory(at: documents, withIntermediateDirectories: true)
    commandURL = documents.appendingPathComponent("command.json")
    resultURL = documents.appendingPathComponent("result.json")
    screenshotURL = documents.appendingPathComponent("screenshot.png")
  }

  func poll(_ run: (String, [String]) -> Reply) {
    guard FileManager.default.fileExists(atPath: commandURL.path) else { return }
    lastCommand = Date()
    let data = try? Data(contentsOf: commandURL)
    try? FileManager.default.removeItem(at: commandURL)
    var reply: Reply = ["id": ""]
    var line = "?"
    if let data, let request = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
      let id = request["id"] as? String, let name = request["command"] as? String
    {
      let args = (request["args"] as? [Any] ?? []).compactMap { $0 as? String }
      reply["id"] = id
      line = ([name] + args).joined(separator: " ")
      if let expires = request["expires"] as? Double, Date().timeIntervalSince1970 > expires + 30 {
        reply["error"] = "expired before it ran"
      } else {
        var outcome: Reply = [:]
        if let exception = CatchException({ outcome = run(name, args) }) {
          outcome = ["error": "XCTest stopped the command: \(exception)"]
        }
        reply.merge(outcome) { _, new in new }
      }
    } else {
      reply["error"] = "unreadable command"
    }
    let error = reply["error"] as? String
    reply["done"] = error == nil
    reply["error"] = error ?? NSNull()
    write(reply)
    let id = reply["id"] as? String ?? ""
    print("COMMAND \(id) \(line.replacingOccurrences(of: "\n", with: " ")): \(error ?? "done")")
  }

  private func write(_ reply: Reply) {
    var reply = reply
    if !JSONSerialization.isValidJSONObject(reply) {
      reply = ["id": reply["id"] as? String ?? "", "done": false, "error": "the answer was not JSON"]
    }
    guard let data = try? JSONSerialization.data(withJSONObject: reply, options: [.sortedKeys])
    else { return }
    try? data.write(to: resultURL, options: .atomic)
  }

  func saveScreenshot() -> Reply {
    let png = XCUIScreen.main.screenshot().pngRepresentation
    do {
      try png.write(to: screenshotURL, options: .atomic)
    } catch {
      return ["error": "the screenshot was not saved: \(error)"]
    }
    return ["file": "Documents/screenshot.png", "bytes": png.count]
  }
}
