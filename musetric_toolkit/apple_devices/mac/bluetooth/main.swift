import AppKit
import CoreBluetooth
import Foundation
import IOBluetooth

let settleSeconds = 5.0
let usage = "list | connect <address> | disconnect <address>, then --out <file> [--auth-wait <seconds>]"

final class Output {
  private let handle: FileHandle?

  init(path: String?) {
    if let path {
      FileManager.default.createFile(atPath: path, contents: nil)
      handle = FileHandle(forWritingAtPath: path)
    } else {
      handle = nil
    }
  }

  func write(_ object: [String: Any]) {
    let options: JSONSerialization.WritingOptions = [.sortedKeys, .withoutEscapingSlashes]
    guard var line = try? JSONSerialization.data(withJSONObject: object, options: options) else { return }
    line.append(0x0A)
    if let handle {
      handle.write(line)
      try? handle.synchronize()
    } else {
      FileHandle.standardOutput.write(line)
    }
  }
}

struct Request {
  var command = ""
  var address: String?
  var out: String?
  var authWait = 600.0
  var problem: String?
}

func normalize(_ address: String) -> String? {
  let value = address.uppercased().replacingOccurrences(of: "-", with: ":")
  let pattern = "^([0-9A-F]{2}:){5}[0-9A-F]{2}$"
  return value.range(of: pattern, options: .regularExpression) == nil ? nil : value
}

func parse(_ arguments: [String]) -> Request {
  var request = Request()
  var positional: [String] = []
  var index = 0
  while index < arguments.count {
    let argument = arguments[index]
    if argument == "--out" || argument == "--auth-wait" {
      guard index + 1 < arguments.count else {
        request.problem = "\(argument) needs a value"
        return request
      }
      let value = arguments[index + 1]
      if argument == "--out" {
        request.out = value
      } else if let seconds = Double(value), seconds >= 0 {
        request.authWait = seconds
      } else {
        request.problem = "--auth-wait needs seconds"
      }
      index += 2
    } else if argument.hasPrefix("-psn_") {
      index += 1
    } else {
      positional.append(argument)
      index += 1
    }
  }
  request.command = positional.first ?? ""
  switch request.command {
  case "list":
    if positional.count != 1 { request.problem = "list takes no address" }
  case "connect", "disconnect":
    if positional.count != 2 {
      request.problem = "\(request.command) takes exactly one address"
    } else if let address = normalize(positional[1]) {
      request.address = address
    } else {
      request.problem = "bad address \(positional[1]); expected XX:XX:XX:XX:XX:XX"
    }
  default:
    request.problem = "refused command \"\(request.command)\"; allowed: \(usage)"
  }
  return request
}

func authorizationName(_ value: CBManagerAuthorization) -> String {
  switch value {
  case .allowedAlways: return "allowed"
  case .denied: return "denied"
  case .restricted: return "restricted"
  case .notDetermined: return "notDetermined"
  @unknown default: return "unknown"
  }
}

let majorNames: [UInt32: String] = [
  0x00: "miscellaneous", 0x01: "computer", 0x02: "phone", 0x03: "network",
  0x04: "audio", 0x05: "peripheral", 0x06: "imaging", 0x07: "wearable",
  0x08: "toy", 0x09: "health", 0x1F: "uncategorized",
]

let audioMinorNames: [UInt32: String] = [
  0x01: "headset", 0x02: "hands-free", 0x04: "microphone", 0x05: "loudspeaker",
  0x06: "headphones", 0x07: "portable audio", 0x08: "car audio",
  0x09: "set-top box", 0x0A: "hifi audio", 0x0B: "vcr", 0x0C: "video camera",
  0x0D: "camcorder", 0x0E: "video monitor", 0x0F: "video display and loudspeaker",
  0x10: "video conferencing", 0x12: "gaming toy",
]

func pairedDevices() -> [IOBluetoothDevice] {
  (IOBluetoothDevice.pairedDevices() ?? []).compactMap { $0 as? IOBluetoothDevice }
}

func address(of device: IOBluetoothDevice) -> String {
  normalize(device.addressString ?? "") ?? (device.addressString ?? "")
}

func describe(_ device: IOBluetoothDevice) -> [String: Any] {
  let major = UInt32(device.deviceClassMajor)
  let minor = UInt32(device.deviceClassMinor)
  let isAudio = major == 0x04
  let kind = isAudio ? audioMinorNames[minor] ?? "audio" : majorNames[major] ?? "unknown"
  return [
    "name": device.name ?? NSNull(),
    "address": address(of: device),
    "paired": device.isPaired(),
    "connected": device.isConnected(),
    "isAudio": isAudio,
    "majorClass": Int(major),
    "minorClass": Int(minor),
    "kind": kind,
    "classOfDevice": String(format: "0x%06X", UInt32(device.classOfDevice)),
  ]
}

func powerName() -> String {
  guard let controller = IOBluetoothHostController.default() else { return "unavailable" }
  switch controller.powerState.rawValue {
  case 1: return "on"
  case 0: return "off"
  default: return "uninitialized"
  }
}

final class Agent: NSObject, CBCentralManagerDelegate {
  let request: Request
  let output: Output
  var manager: CBCentralManager?
  var timer: Timer?

  init(request: Request) {
    self.request = request
    output = Output(path: request.out)
  }

  func finish(_ ok: Bool, _ fields: [String: Any]) -> Never {
    var result = fields
    result["type"] = "result"
    result["ok"] = ok
    result["command"] = request.command
    if let address = request.address { result["address"] = address }
    output.write(result)
    exit(ok ? 0 : 1)
  }

  func start() {
    output.write([
      "type": "start",
      "command": request.command,
      "address": request.address ?? NSNull(),
      "pid": Int(ProcessInfo.processInfo.processIdentifier),
      "time": ISO8601DateFormatter().string(from: Date()),
    ])
    if let problem = request.problem { finish(false, ["error": "usage", "message": problem]) }
    let authorization = CBManager.authorization
    switch authorization {
    case .allowedAlways:
      perform()
    case .notDetermined where request.command == "list":
      ask()
    case .notDetermined:
      finish(false, [
        "error": "not-authorized",
        "authorization": "notDetermined",
        "message": "Bluetooth is not allowed yet; run list so that macOS asks the person at the Mac",
      ])
    default:
      finish(false, [
        "error": "not-authorized",
        "authorization": authorizationName(authorization),
        "message": "a person allows it in System Settings, Privacy & Security, Bluetooth",
      ])
    }
  }

  func ask() {
    output.write([
      "type": "authorization",
      "authorization": "notDetermined",
      "waiting": true,
      "waitSeconds": request.authWait,
      "message": "macOS asks the person at the Mac to allow Bluetooth for Musetric Agent Bluetooth",
    ])
    manager = CBCentralManager(delegate: self, queue: .main)
    let deadline = Date().addingTimeInterval(request.authWait)
    timer = Timer.scheduledTimer(withTimeInterval: 0.25, repeats: true) { [weak self] _ in
      guard let self else { return }
      if CBManager.authorization != .notDetermined {
        self.answered()
      } else if Date() >= deadline {
        self.finish(false, [
          "error": "not-authorized",
          "authorization": "notDetermined",
          "message": "nobody has answered the Bluetooth prompt",
        ])
      }
    }
  }

  func centralManagerDidUpdateState(_ central: CBCentralManager) {
    if timer != nil, CBManager.authorization != .notDetermined { answered() }
  }

  func answered() {
    timer?.invalidate()
    timer = nil
    let authorization = CBManager.authorization
    output.write(["type": "authorization", "authorization": authorizationName(authorization), "waiting": false])
    if authorization == .allowedAlways {
      perform()
    } else {
      finish(false, ["error": "not-authorized", "authorization": authorizationName(authorization)])
    }
  }

  func perform() {
    if request.command == "list" {
      let devices = pairedDevices()
      for device in devices {
        var line = describe(device)
        line["type"] = "device"
        output.write(line)
      }
      finish(true, ["power": powerName(), "count": devices.count])
    }
    guard let wanted = request.address else { finish(false, ["error": "usage"]) }
    guard let device = pairedDevices().first(where: { address(of: $0) == wanted }) else {
      finish(false, ["error": "not-paired", "message": "no paired device has this address; this app never pairs"])
    }
    let power = powerName()
    if power != "on" {
      finish(false, ["error": "bluetooth-off", "power": power, "device": describe(device)])
    }
    let connect = request.command == "connect"
    let before = device.isConnected()
    if before == connect {
      finish(true, ["changed": false, "before": ["connected": before], "device": describe(device)])
    }
    let began = Date()
    let status = connect ? device.openConnection() : device.closeConnection()
    let deadline = Date().addingTimeInterval(settleSeconds)
    timer = Timer.scheduledTimer(withTimeInterval: 0.1, repeats: true) { [weak self] _ in
      guard let self else { return }
      let now = device.isConnected()
      if now == connect || Date() >= deadline {
        var fields: [String: Any] = [
          "changed": now != before,
          "ioReturn": String(format: "0x%08X", UInt32(bitPattern: status)),
          "waitedMs": Int(Date().timeIntervalSince(began) * 1000),
          "before": ["connected": before],
          "device": describe(device),
        ]
        if now != connect { fields["error"] = "state-unchanged" }
        self.finish(now == connect, fields)
      }
    }
  }
}

let agent = Agent(request: parse(Array(CommandLine.arguments.dropFirst())))
let application = NSApplication.shared
application.setActivationPolicy(.accessory)
Timer.scheduledTimer(withTimeInterval: 0, repeats: false) { _ in agent.start() }
application.run()
