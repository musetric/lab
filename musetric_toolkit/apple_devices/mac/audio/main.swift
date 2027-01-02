import CoreAudio
import Foundation

let volumeLimit = 75.0
let tolerance: Float32 = 0.0005
let snapshotKind = "musetric-agent-audio-snapshot"
let systemObject = AudioObjectID(kAudioObjectSystemObject)
let outputScope = kAudioObjectPropertyScopeOutput
let inputScope = kAudioObjectPropertyScopeInput
let globalScope = kAudioObjectPropertyScopeGlobal
let mainElement = kAudioObjectPropertyElementMain

let usageText = """
  usage: audio.zsh <command> [options]
    list                                  every device, then the defaults and the volume
    get                                   the defaults, the volume and the mute, one line
    set-output <uid|name|builtin>         [--volume <0..100>] [--force] [--dry-run]
    set-system-output <uid|name|builtin>  [--volume <0..100>] [--force] [--dry-run]
    set-input <uid|name|builtin>          [--dry-run]
    volume <0..100>                       [--force] [--dry-run]
    mute on|off                           [--force] [--dry-run]
    save <file>
    restore <file>                        [--force] [--dry-run]
  A volume above 75 needs --force. --dry-run reports what would change and changes nothing.

  """

let writableSelectors: Set<AudioObjectPropertySelector> = [
  kAudioDevicePropertyVolumeScalar,
  kAudioDevicePropertyMute,
  kAudioHardwarePropertyDefaultOutputDevice,
  kAudioHardwarePropertyDefaultInputDevice,
  kAudioHardwarePropertyDefaultSystemOutputDevice,
]

struct Failure: Error {
  var exit: Int32
  var error: String
  var message: String
  var extra: [String: Any] = [:]
}

func usageFailure(_ message: String) -> Failure {
  Failure(exit: 2, error: "usage", message: message)
}

let clock = ISO8601DateFormatter()
func now() -> String { clock.string(from: Date()) }

func emit(_ object: [String: Any]) {
  let options: JSONSerialization.WritingOptions = [.sortedKeys, .withoutEscapingSlashes]
  guard var line = try? JSONSerialization.data(withJSONObject: object, options: options) else {
    FileHandle.standardError.write(Data("cannot encode a line as JSON\n".utf8))
    return
  }
  line.append(0x0A)
  FileHandle.standardOutput.write(line)
}

func orNull(_ value: Any?) -> Any { value ?? NSNull() }

func percent(_ scalar: Float32) -> Double { (Double(scalar) * 1000).rounded() / 10 }

func number(_ value: Double) -> Any { Decimal(string: String(value)) ?? value }

func fourCC(_ value: UInt32) -> String {
  let bytes = [24, 16, 8, 0].map { UInt8((value >> $0) & 0xFF) }
  if bytes.allSatisfy({ $0 >= 0x20 && $0 < 0x7F }) { return String(decoding: bytes, as: UTF8.self) }
  return String(format: "0x%08X", value)
}

func describe(_ status: OSStatus) -> String { "\(fourCC(UInt32(bitPattern: status))) (\(status))" }

func address(
  _ selector: AudioObjectPropertySelector,
  _ scope: AudioObjectPropertyScope = globalScope,
  _ element: AudioObjectPropertyElement = mainElement
) -> AudioObjectPropertyAddress {
  AudioObjectPropertyAddress(mSelector: selector, mScope: scope, mElement: element)
}

func has(_ object: AudioObjectID, _ property: AudioObjectPropertyAddress) -> Bool {
  var where_ = property
  return AudioObjectHasProperty(object, &where_)
}

func isSettable(_ object: AudioObjectID, _ property: AudioObjectPropertyAddress) -> Bool {
  var where_ = property
  var settable: DarwinBoolean = false
  return AudioObjectIsPropertySettable(object, &where_, &settable) == noErr && settable.boolValue
}

func read<T>(_ object: AudioObjectID, _ property: AudioObjectPropertyAddress, _ zero: T) -> T? {
  var where_ = property
  var value = zero
  var size = UInt32(MemoryLayout<T>.size)
  let status = withUnsafeMutablePointer(to: &value) {
    AudioObjectGetPropertyData(object, &where_, 0, nil, &size, $0)
  }
  return status == noErr ? value : nil
}

func readString(_ object: AudioObjectID, _ property: AudioObjectPropertyAddress) -> String? {
  var where_ = property
  var value: Unmanaged<CFString>?
  var size = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
  let status = withUnsafeMutablePointer(to: &value) {
    AudioObjectGetPropertyData(object, &where_, 0, nil, &size, $0)
  }
  guard status == noErr, let value else { return nil }
  return value.takeRetainedValue() as String
}

func write<T>(_ object: AudioObjectID, _ property: AudioObjectPropertyAddress, _ newValue: T) -> OSStatus {
  guard writableSelectors.contains(property.mSelector) else {
    return OSStatus(kAudioHardwareIllegalOperationError)
  }
  #if MUSETRIC_NO_WRITES
    return OSStatus(bitPattern: 0x6E6F_7772)
  #else
    var where_ = property
    var value = newValue
    let size = UInt32(MemoryLayout<T>.size)
    return withUnsafeMutablePointer(to: &value) {
      AudioObjectSetPropertyData(object, &where_, 0, nil, size, $0)
    }
  #endif
}

func check(_ status: OSStatus, _ what: String) throws {
  guard status == noErr else {
    throw Failure(exit: 1, error: "coreaudio", message: "\(what) failed: \(describe(status))")
  }
}

func useOwnNotificationThread() {
  var runLoop: CFRunLoop?
  var where_ = address(kAudioHardwarePropertyRunLoop)
  _ = withUnsafeMutablePointer(to: &runLoop) {
    AudioObjectSetPropertyData(systemObject, &where_, 0, nil, UInt32(MemoryLayout<CFRunLoop?>.size), $0)
  }
}

func transportName(_ code: UInt32) -> String {
  switch code {
  case kAudioDeviceTransportTypeBuiltIn: return "built-in"
  case kAudioDeviceTransportTypeBluetooth: return "bluetooth"
  case kAudioDeviceTransportTypeBluetoothLE: return "bluetooth-le"
  case kAudioDeviceTransportTypeVirtual: return "virtual"
  case kAudioDeviceTransportTypeUSB: return "usb"
  case kAudioDeviceTransportTypeAggregate: return "aggregate"
  case kAudioDeviceTransportTypeAutoAggregate: return "auto-aggregate"
  case kAudioDeviceTransportTypeHDMI: return "hdmi"
  case kAudioDeviceTransportTypeDisplayPort: return "displayport"
  case kAudioDeviceTransportTypeAirPlay: return "airplay"
  case kAudioDeviceTransportTypeThunderbolt: return "thunderbolt"
  case kAudioDeviceTransportTypePCI: return "pci"
  case kAudioDeviceTransportTypeFireWire: return "firewire"
  case kAudioDeviceTransportTypeAVB: return "avb"
  case kAudioDeviceTransportTypeContinuityCaptureWired,
    kAudioDeviceTransportTypeContinuityCaptureWireless:
    return "continuity-capture"
  case kAudioDeviceTransportTypeUnknown: return "unknown"
  default: return "other"
  }
}

func channelCount(_ id: AudioObjectID, _ scope: AudioObjectPropertyScope) -> Int {
  var where_ = address(kAudioDevicePropertyStreamConfiguration, scope)
  var size: UInt32 = 0
  guard AudioObjectGetPropertyDataSize(id, &where_, 0, nil, &size) == noErr, size > 0 else { return 0 }
  let raw = UnsafeMutableRawPointer.allocate(
    byteCount: Int(size), alignment: MemoryLayout<AudioBufferList>.alignment)
  defer { raw.deallocate() }
  guard AudioObjectGetPropertyData(id, &where_, 0, nil, &size, raw) == noErr else { return 0 }
  let buffers = UnsafeMutableAudioBufferListPointer(raw.assumingMemoryBound(to: AudioBufferList.self))
  return buffers.reduce(0) { $0 + Int($1.mNumberChannels) }
}

func flag(_ id: AudioObjectID, _ selector: AudioObjectPropertySelector) -> Bool {
  (read(id, address(selector), UInt32(0)) ?? 0) != 0
}

struct Device {
  let id: AudioObjectID
  let uid: String
  let name: String
  let manufacturer: String?
  let transportCode: UInt32
  let classID: AudioClassID
  let inputChannels: Int
  let outputChannels: Int
  let sampleRate: Double?
  let hidden: Bool
  let alive: Bool
  let running: Bool

  init(_ id: AudioObjectID) {
    self.id = id
    uid = readString(id, address(kAudioDevicePropertyDeviceUID)) ?? ""
    name = readString(id, address(kAudioObjectPropertyName)) ?? ""
    manufacturer = readString(id, address(kAudioObjectPropertyManufacturer))
    transportCode = read(id, address(kAudioDevicePropertyTransportType), UInt32(0)) ?? 0
    classID = read(id, address(kAudioObjectPropertyClass), AudioClassID(0)) ?? 0
    inputChannels = channelCount(id, inputScope)
    outputChannels = channelCount(id, outputScope)
    sampleRate = read(id, address(kAudioDevicePropertyNominalSampleRate), Float64(0))
    hidden = flag(id, kAudioDevicePropertyIsHidden)
    alive = flag(id, kAudioDevicePropertyDeviceIsAlive)
    running = flag(id, kAudioDevicePropertyDeviceIsRunningSomewhere)
  }

  var transport: String { transportName(transportCode) }

  var aggregate: Bool {
    classID == kAudioAggregateDeviceClassID
      || transportCode == kAudioDeviceTransportTypeAggregate
      || transportCode == kAudioDeviceTransportTypeAutoAggregate
  }

  func channels(_ scope: AudioObjectPropertyScope) -> Int {
    scope == inputScope ? inputChannels : outputChannels
  }

  var ref: [String: Any] { ["id": Int(id), "uid": uid, "name": name, "transport": transport] }
}

func allDevices() -> [Device] {
  var where_ = address(kAudioHardwarePropertyDevices)
  var size: UInt32 = 0
  guard AudioObjectGetPropertyDataSize(systemObject, &where_, 0, nil, &size) == noErr else { return [] }
  let count = Int(size) / MemoryLayout<AudioObjectID>.size
  var ids = [AudioObjectID](repeating: 0, count: count)
  guard AudioObjectGetPropertyData(systemObject, &where_, 0, nil, &size, &ids) == noErr else { return [] }
  return ids.prefix(Int(size) / MemoryLayout<AudioObjectID>.size).map(Device.init)
}

func refusedAggregate(_ device: Device) -> Failure {
  Failure(
    exit: 3, error: "refused-aggregate",
    message: "\(device.name) is an aggregate device; this tool never touches one",
    extra: ["device": device.ref])
}

struct Control {
  var kind: String
  var elements: [AudioObjectPropertyElement]
}

func control(_ device: Device, _ selector: AudioObjectPropertySelector, _ scope: AudioObjectPropertyScope)
  -> Control
{
  if has(device.id, address(selector, scope, mainElement)) {
    return Control(kind: "main", elements: [mainElement])
  }
  let count = device.channels(scope)
  let elements =
    count == 0
    ? [] : (1...count).map { AudioObjectPropertyElement($0) }.filter { has(device.id, address(selector, scope, $0)) }
  return Control(kind: elements.isEmpty ? "none" : "channels", elements: elements)
}

struct Level {
  var volumeControl: Control
  var muteControl: Control
  var scalars: [AudioObjectPropertyElement: Float32] = [:]
  var mutes: [AudioObjectPropertyElement: UInt32] = [:]

  init(_ device: Device, _ scope: AudioObjectPropertyScope) {
    volumeControl = control(device, kAudioDevicePropertyVolumeScalar, scope)
    muteControl = control(device, kAudioDevicePropertyMute, scope)
    for element in volumeControl.elements {
      scalars[element] = read(device.id, address(kAudioDevicePropertyVolumeScalar, scope, element), Float32(0))
    }
    for element in muteControl.elements {
      mutes[element] = read(device.id, address(kAudioDevicePropertyMute, scope, element), UInt32(0))
    }
  }

  var volume: Double? {
    scalars.isEmpty ? nil : percent(scalars.values.reduce(0, +) / Float32(scalars.count))
  }
  var loudest: Double? { scalars.values.max().map(percent) }
  var muted: Bool? { mutes.isEmpty ? nil : mutes.values.allSatisfy { $0 != 0 } }

  var json: [String: Any] {
    var result: [String: Any] = [
      "volume": orNull(volume.map(number)), "muted": orNull(muted),
      "volumeControl": volumeControl.kind, "muteControl": muteControl.kind,
    ]
    if volumeControl.kind == "channels" {
      result["channelVolumes"] = Dictionary(uniqueKeysWithValues: scalars.map { (String($0.key), number(percent($0.value))) })
    }
    return result
  }

  var snapshot: [String: Any] {
    [
      "volume": orNull(volume.map(number)), "muted": orNull(muted),
      "volumeScalars": Dictionary(uniqueKeysWithValues: scalars.map { (String($0.key), Double($0.value)) }),
      "mutes": Dictionary(uniqueKeysWithValues: mutes.map { (String($0.key), Int($0.value)) }),
    ]
  }
}

func requireSettable(_ device: Device, _ selector: AudioObjectPropertySelector, _ control: Control, _ what: String)
  throws
{
  guard control.kind != "none" else {
    throw Failure(
      exit: 1, error: "no-\(what)-control", message: "\(device.name) has no output \(what) control",
      extra: ["device": device.ref])
  }
  for element in control.elements where !isSettable(device.id, address(selector, outputScope, element)) {
    throw Failure(
      exit: 1, error: "\(what)-not-settable", message: "the \(what) of \(device.name) cannot be set",
      extra: ["device": device.ref])
  }
}

func setVolume(_ device: Device, _ value: Double, dryRun: Bool) throws -> Bool {
  if device.aggregate { throw refusedAggregate(device) }
  let level = Level(device, outputScope)
  try requireSettable(device, kAudioDevicePropertyVolumeScalar, level.volumeControl, "volume")
  let target = Float32(value / 100)
  let pending = level.volumeControl.elements.filter { abs((level.scalars[$0] ?? -1) - target) > tolerance }
  if pending.isEmpty { return false }
  if dryRun { return true }
  for element in pending {
    try check(
      write(device.id, address(kAudioDevicePropertyVolumeScalar, outputScope, element), target),
      "setting the volume of \(device.name)")
  }
  usleep(100_000)
  return true
}

func setMute(_ device: Device, _ on: Bool, dryRun: Bool) throws -> Bool {
  if device.aggregate { throw refusedAggregate(device) }
  let level = Level(device, outputScope)
  try requireSettable(device, kAudioDevicePropertyMute, level.muteControl, "mute")
  let pending = level.muteControl.elements.filter { level.mutes[$0].map { ($0 != 0) != on } ?? true }
  if pending.isEmpty { return false }
  if dryRun { return true }
  for element in pending {
    try check(
      write(device.id, address(kAudioDevicePropertyMute, outputScope, element), UInt32(on ? 1 : 0)),
      "setting the mute of \(device.name)")
  }
  usleep(100_000)
  return true
}

enum Role: String, CaseIterable {
  case output, input, systemOutput

  var selector: AudioObjectPropertySelector {
    switch self {
    case .output: return kAudioHardwarePropertyDefaultOutputDevice
    case .input: return kAudioHardwarePropertyDefaultInputDevice
    case .systemOutput: return kAudioHardwarePropertyDefaultSystemOutputDevice
    }
  }

  var scope: AudioObjectPropertyScope { self == .input ? inputScope : outputScope }

  var canBeDefault: AudioObjectPropertySelector {
    self == .systemOutput
      ? kAudioDevicePropertyDeviceCanBeDefaultSystemDevice : kAudioDevicePropertyDeviceCanBeDefaultDevice
  }

  var label: String {
    switch self {
    case .output: return "output"
    case .input: return "input"
    case .systemOutput: return "system output"
    }
  }
}

func defaultDevice(_ role: Role) -> AudioObjectID? {
  guard let id = read(systemObject, address(role.selector), AudioObjectID(0)),
    id != AudioObjectID(kAudioObjectUnknown)
  else { return nil }
  return id
}

func defaults() -> [String: Any] {
  var result: [String: Any] = [:]
  for role in Role.allCases { result[role.rawValue] = orNull(defaultDevice(role).map { Device($0).ref }) }
  return result
}

func state() -> [String: Any] {
  var result = defaults()
  result["volume"] = NSNull()
  result["muted"] = NSNull()
  if let id = defaultDevice(.output) { result.merge(Level(Device(id), outputScope).json) { $1 } }
  if let id = defaultDevice(.input) {
    let level = Level(Device(id), inputScope)
    result["inputVolume"] = orNull(level.volume.map(number))
    result["inputMuted"] = orNull(level.muted)
  }
  return result
}

func resolve(_ spec: String, for role: Role) throws -> Device {
  let devices = allDevices()
  let usable = devices.filter { $0.channels(role.scope) > 0 }
  let device: Device
  if spec == "builtin" {
    let preferred = role == .input ? "BuiltInMicrophoneDevice" : "BuiltInSpeakerDevice"
    let builtIn = usable.filter { $0.transportCode == kAudioDeviceTransportTypeBuiltIn && !$0.hidden }
    guard let found = builtIn.first(where: { $0.uid == preferred }) ?? builtIn.first else {
      throw Failure(exit: 1, error: "not-found", message: "no built-in \(role == .input ? "input" : "output") device")
    }
    device = found
  } else if let byUID = devices.first(where: { $0.uid == spec }) {
    device = byUID
  } else {
    let byName = usable.filter { $0.name == spec }
    guard byName.count == 1 else {
      throw Failure(
        exit: 1, error: byName.isEmpty ? "not-found" : "ambiguous",
        message: byName.isEmpty
          ? "no device with UID or \(role.label) name \"\(spec)\"; see list"
          : "\(byName.count) devices are named \"\(spec)\"; give the UID",
        extra: ["candidates": byName.map(\.ref)])
    }
    device = byName[0]
  }
  if device.aggregate { throw refusedAggregate(device) }
  guard device.channels(role.scope) > 0 else {
    throw Failure(
      exit: 1, error: "wrong-direction", message: "\(device.name) has no \(role.scope == inputScope ? "input" : "output") channels",
      extra: ["device": device.ref])
  }
  if let can = read(device.id, address(role.canBeDefault, role.scope), UInt32(0)), can == 0 {
    throw Failure(
      exit: 1, error: "cannot-be-default", message: "\(device.name) cannot be the default \(role.label)",
      extra: ["device": device.ref])
  }
  return device
}

func setDefault(_ role: Role, _ device: Device, dryRun: Bool) throws -> Bool {
  if device.aggregate { throw refusedAggregate(device) }
  if defaultDevice(role) == device.id { return false }
  if dryRun { return true }
  try check(write(systemObject, address(role.selector), device.id), "setting the default \(role.label)")
  let deadline = Date().addingTimeInterval(2)
  while defaultDevice(role) != device.id && Date() < deadline { usleep(50_000) }
  return true
}

struct Request {
  var command = ""
  var operand = ""
  var options: Set<String> = []
  var force = false
  var dryRun = false
  var volume: Double?
  var mute = false
}

let allowedOptions: [String: Set<String>] = [
  "list": [], "get": [], "save": [],
  "set-output": ["--volume", "--force", "--dry-run"],
  "set-system-output": ["--volume", "--force", "--dry-run"],
  "set-input": ["--dry-run"],
  "volume": ["--force", "--dry-run"],
  "mute": ["--force", "--dry-run"],
  "restore": ["--force", "--dry-run"],
]
let takesOperand: Set<String> = [
  "set-output", "set-system-output", "set-input", "volume", "mute", "save", "restore",
]

func parseVolume(_ text: String) throws -> Double {
  guard let value = Double(text), value.isFinite, (0...100).contains(value) else {
    throw usageFailure("a volume is a number from 0 to 100, not \(text)")
  }
  return value
}

func refusedLoud(_ what: String, _ value: Double) -> Failure {
  Failure(
    exit: 3, error: "refused-loud",
    message: "\(what) is \(String(format: "%g", value)), above \(Int(volumeLimit)); pass --force only if the person at the Mac wants it that loud")
}

func parse(_ arguments: [String]) throws -> Request {
  var request = Request()
  var positional: [String] = []
  var index = 0
  while index < arguments.count {
    let argument = arguments[index]
    if argument == "-h" || argument == "--help" {
      request.command = "help"
      return request
    }
    if argument.hasPrefix("--") {
      request.options.insert(argument)
      switch argument {
      case "--force": request.force = true
      case "--dry-run": request.dryRun = true
      case "--volume":
        guard index + 1 < arguments.count else { throw usageFailure("--volume needs a value") }
        request.volume = try parseVolume(arguments[index + 1])
        index += 1
      default: throw usageFailure("unknown option \(argument)")
      }
    } else {
      positional.append(argument)
    }
    index += 1
  }
  guard let command = positional.first else { throw usageFailure("no command") }
  if command == "help" {
    request.command = "help"
    return request
  }
  guard let allowed = allowedOptions[command] else { throw usageFailure("unknown command \(command)") }
  request.command = command
  if let extra = request.options.subtracting(allowed).sorted().first {
    throw usageFailure("\(command) takes no \(extra)")
  }
  let operands = positional.dropFirst()
  if takesOperand.contains(command) {
    guard operands.count == 1 else { throw usageFailure("\(command) takes exactly one argument") }
    request.operand = operands.first!
  } else if !operands.isEmpty {
    throw usageFailure("\(command) takes no argument")
  }
  switch command {
  case "volume":
    request.volume = try parseVolume(request.operand)
  case "mute":
    guard request.operand == "on" || request.operand == "off" else { throw usageFailure("mute takes on or off") }
    request.mute = request.operand == "on"
  default:
    break
  }
  if let volume = request.volume, volume > volumeLimit, !request.force { throw refusedLoud("the volume asked", volume) }
  return request
}

func result(_ request: Request, _ ok: Bool, _ fields: [String: Any]) -> [String: Any] {
  var line = fields
  line.merge(["type": "result", "command": request.command, "ok": ok, "time": now()]) { $1 }
  return line
}

func runList(_ request: Request) -> Int32 {
  let output = defaultDevice(.output)
  let input = defaultDevice(.input)
  let system = defaultDevice(.systemOutput)
  let devices = allDevices()
  for device in devices {
    var line: [String: Any] = [
      "type": "device", "id": Int(device.id), "uid": device.uid, "name": device.name,
      "manufacturer": orNull(device.manufacturer),
      "transport": device.transport, "transportCode": fourCC(device.transportCode),
      "inputChannels": device.inputChannels, "outputChannels": device.outputChannels,
      "sampleRate": orNull(device.sampleRate),
      "isDefaultOutput": device.id == output, "isDefaultInput": device.id == input,
      "isDefaultSystemOutput": device.id == system,
      "aggregate": device.aggregate, "hidden": device.hidden, "alive": device.alive, "running": device.running,
    ]
    if device.outputChannels > 0 {
      let level = Level(device, outputScope)
      line["outputVolume"] = orNull(level.volume.map(number))
      line["outputMuted"] = orNull(level.muted)
      line["outputVolumeControl"] = level.volumeControl.kind
    }
    if device.inputChannels > 0 {
      let level = Level(device, inputScope)
      line["inputVolume"] = orNull(level.volume.map(number))
      line["inputMuted"] = orNull(level.muted)
    }
    emit(line)
  }
  var fields = state()
  fields["count"] = devices.count
  emit(result(request, true, fields))
  return 0
}

func runGet(_ request: Request) -> Int32 {
  emit(result(request, true, state()))
  return 0
}

func runSet(_ role: Role, _ request: Request) throws -> Int32 {
  let target = try resolve(request.operand, for: role)
  let before = defaults()
  var fields: [String: Any] = ["target": target.ref, "before": before, "dryRun": request.dryRun]
  if let volume = request.volume {
    let levelBefore = Level(target, outputScope)
    let changed = try setVolume(target, volume, dryRun: request.dryRun)
    let levelAfter = request.dryRun ? levelBefore : Level(target, outputScope)
    fields["targetLevel"] = ["before": levelBefore.json, "after": levelAfter.json, "changed": changed]
  } else if role != .input, defaultDevice(role) != target.id, !request.force {
    let level = Level(target, outputScope)
    if let loudest = level.loudest, loudest > volumeLimit, level.muted != true {
      throw Failure(
        exit: 3, error: "refused-loud",
        message: "\(target.name) is at volume \(loudest); add --volume <0..\(Int(volumeLimit))> to lower it first, or --force",
        extra: ["target": target.ref, "targetLevel": level.json])
    }
  }
  let changed = try setDefault(role, target, dryRun: request.dryRun)
  let applied = request.dryRun || defaultDevice(role) == target.id
  fields["after"] = request.dryRun ? before : defaults()
  fields["changed"] = changed
  if !applied {
    fields["error"] = "not-applied"
    fields["message"] = "the default \(role.label) is still not \(target.name) after 2 s"
  }
  emit(result(request, applied, fields))
  return applied ? 0 : 1
}

func defaultOutput() throws -> Device {
  guard let id = defaultDevice(.output) else {
    throw Failure(exit: 1, error: "no-default-output", message: "there is no default output device")
  }
  let device = Device(id)
  if device.aggregate { throw refusedAggregate(device) }
  return device
}

func runVolume(_ request: Request) throws -> Int32 {
  let device = try defaultOutput()
  let value = request.volume!
  let before = Level(device, outputScope)
  let changed = try setVolume(device, value, dryRun: request.dryRun)
  let after = request.dryRun ? before : Level(device, outputScope)
  emit(
    result(
      request, true,
      [
        "device": device.ref, "requested": number(value), "before": before.json, "after": after.json,
        "changed": changed, "dryRun": request.dryRun,
      ]))
  return 0
}

func runMute(_ request: Request) throws -> Int32 {
  let device = try defaultOutput()
  let before = Level(device, outputScope)
  if !request.mute, !request.force, before.muted == true, let loudest = before.loudest, loudest > volumeLimit {
    throw Failure(
      exit: 3, error: "refused-loud",
      message: "\(device.name) is at volume \(loudest); lower it with volume first, or pass --force",
      extra: ["device": device.ref, "before": before.json])
  }
  let changed = try setMute(device, request.mute, dryRun: request.dryRun)
  let after = request.dryRun ? before : Level(device, outputScope)
  emit(
    result(
      request, true,
      [
        "device": device.ref, "requested": request.operand, "before": before.json, "after": after.json,
        "changed": changed, "dryRun": request.dryRun,
      ]))
  return 0
}

func runSave(_ request: Request) throws -> Int32 {
  let url = URL(fileURLWithPath: request.operand)
  var levels: [String: Any] = [:]
  for device in allDevices() where device.outputChannels > 0 && !device.aggregate && !device.uid.isEmpty {
    let level = Level(device, outputScope)
    if level.volumeControl.kind == "none" && level.muteControl.kind == "none" { continue }
    var entry = level.snapshot
    entry["name"] = device.name
    levels[device.uid] = entry
  }
  let snapshot: [String: Any] = [
    "kind": snapshotKind, "version": 1, "time": now(), "defaults": defaults(), "levels": levels,
  ]
  do {
    let data = try JSONSerialization.data(
      withJSONObject: snapshot, options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes])
    try data.write(to: url, options: .atomic)
  } catch {
    throw Failure(exit: 1, error: "write-failed", message: "cannot write \(url.path): \(error.localizedDescription)")
  }
  var fields = state()
  fields["file"] = url.path
  fields["levels"] = levels.count
  emit(result(request, true, fields))
  return 0
}

struct VolumeWrite {
  let device: Device
  let element: AudioObjectPropertyElement
  let from: Float32
  let to: Float32
}

struct MuteWrite {
  let device: Device
  let element: AudioObjectPropertyElement
  let from: UInt32
  let to: UInt32
}

func runRestore(_ request: Request) throws -> Int32 {
  let url = URL(fileURLWithPath: request.operand)
  guard let data = try? Data(contentsOf: url),
    let snapshot = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
    snapshot["kind"] as? String == snapshotKind, snapshot["version"] as? Int == 1
  else {
    throw Failure(exit: 1, error: "bad-snapshot", message: "\(url.path) is not a snapshot written by save")
  }
  let savedDefaults = snapshot["defaults"] as? [String: Any] ?? [:]
  let savedLevels = snapshot["levels"] as? [String: Any] ?? [:]
  let devices = allDevices()
  func find(_ uid: String) -> Device? { devices.first { $0.uid == uid } }

  var problems: [[String: Any]] = []
  var defaultSets: [(Role, Device)] = []
  for role in Role.allCases {
    guard let saved = savedDefaults[role.rawValue] as? [String: Any], let uid = saved["uid"] as? String else {
      continue
    }
    guard let device = find(uid) else {
      problems.append(["problem": "missing", "role": role.rawValue, "uid": uid, "name": orNull(saved["name"])])
      continue
    }
    if device.aggregate { throw refusedAggregate(device) }
    if defaultDevice(role) != device.id { defaultSets.append((role, device)) }
  }

  var volumeWrites: [VolumeWrite] = []
  var muteWrites: [MuteWrite] = []
  for (uid, value) in savedLevels.sorted(by: { $0.key < $1.key }) {
    guard let saved = value as? [String: Any] else { continue }
    guard let device = find(uid) else {
      problems.append(["problem": "missing", "level": true, "uid": uid, "name": orNull(saved["name"])])
      continue
    }
    if device.aggregate { continue }
    let current = Level(device, outputScope)
    for (key, number) in (saved["volumeScalars"] as? [String: Any] ?? [:]).sorted(by: { $0.key < $1.key }) {
      guard let element = UInt32(key), let to = (number as? NSNumber)?.floatValue else { continue }
      guard let from = current.scalars[element] else {
        problems.append(["problem": "no-volume-control", "uid": uid, "element": Int(element)])
        continue
      }
      if abs(from - to) > tolerance { volumeWrites.append(VolumeWrite(device: device, element: element, from: from, to: to)) }
    }
    for (key, number) in (saved["mutes"] as? [String: Any] ?? [:]).sorted(by: { $0.key < $1.key }) {
      guard let element = UInt32(key), let to = (number as? NSNumber)?.uint32Value else { continue }
      guard let from = current.mutes[element] else {
        problems.append(["problem": "no-mute-control", "uid": uid, "element": Int(element)])
        continue
      }
      if (from != 0) != (to != 0) { muteWrites.append(MuteWrite(device: device, element: element, from: from, to: to)) }
    }
  }

  if !request.force, let loud = volumeWrites.first(where: { percent($0.to) > volumeLimit }) {
    throw refusedLoud("the saved volume of \(loud.device.name)", percent(loud.to))
  }
  for write in volumeWrites
  where !isSettable(write.device.id, address(kAudioDevicePropertyVolumeScalar, outputScope, write.element)) {
    throw Failure(exit: 1, error: "volume-not-settable", message: "the volume of \(write.device.name) cannot be set")
  }
  for write in muteWrites
  where !isSettable(write.device.id, address(kAudioDevicePropertyMute, outputScope, write.element)) {
    throw Failure(exit: 1, error: "mute-not-settable", message: "the mute of \(write.device.name) cannot be set")
  }

  let before = state()
  var steps: [[String: Any]] = []
  for change in volumeWrites {
    var step: [String: Any] = [
      "set": "volume", "device": change.device.ref, "element": Int(change.element),
      "from": number(percent(change.from)), "to": number(percent(change.to)),
    ]
    if !request.dryRun {
      let status = write(
        change.device.id, address(kAudioDevicePropertyVolumeScalar, outputScope, change.element), change.to)
      if status != noErr { step["error"] = describe(status) }
    }
    steps.append(step)
  }
  for change in muteWrites {
    var step: [String: Any] = [
      "set": "mute", "device": change.device.ref, "element": Int(change.element),
      "from": change.from != 0, "to": change.to != 0,
    ]
    if !request.dryRun {
      let status = write(change.device.id, address(kAudioDevicePropertyMute, outputScope, change.element), change.to)
      if status != noErr { step["error"] = describe(status) }
    }
    steps.append(step)
  }
  if !request.dryRun && !steps.isEmpty { usleep(100_000) }
  for (role, device) in defaultSets {
    var step: [String: Any] = [
      "set": "default", "role": role.rawValue,
      "from": orNull(defaultDevice(role).map { Device($0).ref }), "to": device.ref,
    ]
    do {
      step["changed"] = try setDefault(role, device, dryRun: request.dryRun)
      if !request.dryRun && defaultDevice(role) != device.id { step["error"] = "not-applied" }
    } catch let failure as Failure {
      step["error"] = failure.message
    }
    steps.append(step)
  }

  let failed = steps.contains { $0["error"] != nil }
  let ok = problems.isEmpty && !failed
  var fields: [String: Any] = [
    "file": url.path, "savedAt": orNull(snapshot["time"]), "dryRun": request.dryRun,
    "before": before, "after": request.dryRun ? before : state(),
    "steps": steps, "changed": !steps.isEmpty, "problems": problems,
  ]
  if !ok {
    fields["error"] = failed ? "partly-failed" : "incomplete"
    fields["message"] = "restored what could be; see problems and steps"
  }
  emit(result(request, ok, fields))
  return ok ? 0 : 1
}

let arguments = Array(CommandLine.arguments.dropFirst())
let commandName = arguments.first { allowedOptions[$0] != nil } ?? arguments.first ?? ""
do {
  let request = try parse(arguments)
  if request.command == "help" {
    FileHandle.standardOutput.write(Data(usageText.utf8))
    exit(0)
  }
  if !["list", "get", "save"].contains(request.command) { useOwnNotificationThread() }
  let code: Int32
  switch request.command {
  case "list": code = runList(request)
  case "get": code = runGet(request)
  case "set-output": code = try runSet(.output, request)
  case "set-input": code = try runSet(.input, request)
  case "set-system-output": code = try runSet(.systemOutput, request)
  case "volume": code = try runVolume(request)
  case "mute": code = try runMute(request)
  case "save": code = try runSave(request)
  case "restore": code = try runRestore(request)
  default: throw usageFailure("unknown command \(request.command)")
  }
  exit(code)
} catch let failure as Failure {
  var line = failure.extra
  line.merge(
    ["type": "result", "command": commandName, "ok": false, "error": failure.error, "message": failure.message, "time": now()]
  ) { $1 }
  emit(line)
  if failure.exit == 2 { FileHandle.standardError.write(Data(usageText.utf8)) }
  exit(failure.exit)
} catch {
  emit(["type": "result", "command": commandName, "ok": false, "error": "unexpected", "message": "\(error)", "time": now()])
  exit(1)
}
