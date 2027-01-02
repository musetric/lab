import AVFoundation
import XCTest

final class KeepAutomation: XCTestCase {
  @MainActor
  func testKeepAutomation() {
    continueAfterFailure = true
    let env = ProcessInfo.processInfo.environment
    let seconds = Double(env["KEEP_SECONDS"] ?? "43200") ?? 43200
    let start = Date()
    let channel = CommandChannel()
    let keeper = Keeper(channel)
    print("KEEP started for \(Int(seconds)) s")
    var nextKeep = 0.0
    while true {
      let elapsed = Date().timeIntervalSince(start)
      if elapsed >= seconds { break }
      if elapsed >= nextKeep {
        let thermal = ProcessInfo.processInfo.thermalState.rawValue
        print("KEEP \(Int(elapsed)) s, thermal \(thermal)")
        nextKeep = (elapsed / 60).rounded(.down) * 60 + 60
      }
      if let exception = CatchException({ channel.poll(keeper.run) }) {
        print("COMMAND failed: \(exception)")
      }
      Thread.sleep(forTimeInterval: 0.5)
    }
    print("KEEP done")
  }
}

@MainActor
final class Keeper {
  static let settingsTaps: Set<String> = [
    "privacy & security", "microphone", "musetric dev", "display & brightness", "auto-lock",
    "never", "30 seconds", "1 minute", "2 minutes", "3 minutes", "4 minutes", "5 minutes",
    "settings", "back",
  ]
  static let settingsToggles: Set<String> = ["musetric dev"]
  static let siriTexts: Set<String> = ["what time is it"]

  let runner = Bundle.main.bundleIdentifier
  let channel: CommandChannel

  init(_ channel: CommandChannel) {
    self.channel = channel
  }

  func run(_ name: String, _ args: [String]) -> Reply {
    switch name {
    case "ping": return ping(args)
    case "volumeUp": return volume(up: true, args)
    case "volumeDown": return volume(up: false, args)
    case "home": return home(args)
    case "siri": return siri(args)
    case "screenshot": return screenshot(args)
    case "tree": return tree(args)
    case "tap": return tap(args)
    case "tapAt": return tapAt(args)
    case "swipe": return swipe(args)
    case "toggle": return toggle(args)
    case "card": return card(args)
    case "cardTap": return cardTap(args)
    case "controlCenter": return controlCenter(args)
    case "coverSheet": return pullDown("coverSheet", 0.3, 0.5...0.85, 0.7, args)
    case "springboard": return springboardShape(args)
    default: return ["error": "not allowed: \(name)"]
    }
  }

  func ping(_ args: [String]) -> Reply {
    guard args.isEmpty else { return ["error": "usage: ping"] }
    var reply = audio()
    reply["foreground"] = foreground() ?? NSNull()
    reply["limitSteps"] = volumeLimit().steps
    return reply
  }

  func volume(up: Bool, _ args: [String]) -> Reply {
    let usage = up ? "usage: volumeUp N [FROM], N from 1 to 16, FROM from 0 to 16" : "usage: volumeDown N, N from 1 to 16"
    guard args.count == 1 || (up && args.count == 2), let count = Int(args[0]), (1...16).contains(count)
    else {
      return ["error": usage]
    }
    var given: Int?
    if args.count == 2 {
      guard let from = Int(args[1]), (0...16).contains(from) else { return ["error": usage] }
      given = from
    }
    if let refusal = phoneRefusal() { return refusal }
    let before = audio()
    guard up else {
      for index in 0..<count {
        if index > 0 { Thread.sleep(forTimeInterval: 0.15) }
        press(up: false)
      }
      Thread.sleep(forTimeInterval: 0.3)
      return ["presses": count, "before": before, "after": audio()]
    }
    let read = before["steps"] as? Int
    guard let from = read ?? given else {
      return [
        "error": "refused: the volume cannot be read here; pass the step the phone log showed: volumeUp N FROM",
        "before": before,
      ]
    }
    let speaker = AVAudioSession.Port.builtInSpeaker.rawValue
    guard let route = before["route"] as? [String], !route.isEmpty, route.allSatisfy({ $0 == speaker })
    else {
      return ["error": "refused: the output is not the speaker", "before": before]
    }
    let limit = volumeLimit()
    guard from + count <= limit.steps else {
      let period = limit.night ? "night" : "day"
      return [
        "error": "refused: \(from) + \(count) steps is above the \(period) limit of \(limit.steps) of 16",
        "before": before,
      ]
    }
    guard read != nil else {
      for index in 0..<count {
        if index > 0 { Thread.sleep(forTimeInterval: 0.15) }
        press(up: true)
      }
      return ["presses": count, "from": from, "fromSource": "given", "before": before]
    }
    var steps = from
    for press in 1...count {
      self.press(up: true)
      Thread.sleep(forTimeInterval: 0.3)
      let now = audio()
      guard let reached = now["steps"] as? Int, reached == steps + 1 else {
        return [
          "error": "stopped after \(press) of \(count) presses: the volume did not rise by one step",
          "presses": press, "before": before, "after": now,
        ]
      }
      steps = reached
    }
    return ["presses": count, "from": from, "fromSource": "phone", "before": before, "after": audio()]
  }

  func press(up: Bool) {
    #if targetEnvironment(simulator)
    #else
      XCUIDevice.shared.press(up ? .volumeUp : .volumeDown)
    #endif
  }

  func home(_ args: [String]) -> Reply {
    guard args.isEmpty else { return ["error": "usage: home"] }
    if let refusal = phoneRefusal() { return refusal }
    XCUIDevice.shared.press(.home)
    return [:]
  }

  func siri(_ args: [String]) -> Reply {
    let text = args.isEmpty ? "What time is it" : args.joined(separator: " ")
    let plain = text.lowercased().filter { $0.isLetter || $0.isNumber || $0 == " " }
    guard Self.siriTexts.contains(plain.split(separator: " ").joined(separator: " ")) else {
      return ["error": "refused: Siri hears only \(Self.siriTexts.sorted())"]
    }
    if let refusal = phoneRefusal() { return refusal }
    XCUIDevice.shared.siriService.activate(voiceRecognitionText: text)
    return ["text": text]
  }

  func screenshot(_ args: [String]) -> Reply {
    guard args.isEmpty else { return ["error": "usage: screenshot"] }
    if let refusal = phoneRefusal() { return refusal }
    return channel.saveScreenshot()
  }

  func audio() -> Reply {
    let route = AVAudioSession.sharedInstance().currentRoute.outputs.map { $0.portType.rawValue }
    var volume: Float = -1
    if let failure = ReadMediaVolume(&volume) {
      return ["volumeError": failure, "route": route]
    }
    return [
      "volume": Double((volume * 100).rounded()) / 100,
      "steps": Int((volume * 16).rounded()),
      "route": route,
    ]
  }

  func volumeLimit() -> (steps: Int, night: Bool) {
    let hour = Calendar(identifier: .gregorian).component(.hour, from: Date())
    let night = hour >= 22 || hour < 8
    return (night ? 4 : 8, night)
  }

  func foreground() -> String? {
    for id in [AppId.dev, AppId.settings, runner].compactMap({ $0 })
    where XCUIApplication(bundleIdentifier: id).state == .runningForeground {
      return id
    }
    return homeScreenShown() ? AppId.springboard : nil
  }

  func homeScreenShown() -> Bool {
    let icons = XCUIApplication(bundleIdentifier: AppId.springboard).icons
    for index in 0..<min(icons.count, 40) {
      let icon = icons.element(boundBy: index)
      if icon.exists && icon.isHittable { return true }
    }
    return false
  }

  func phoneRefusal() -> Reply? {
    guard foreground() == nil else { return nil }
    return [
      "error": "refused: the app in front is not Musetric Dev, Settings or the home screen",
      "foreground": NSNull(),
    ]
  }

  func front(checked: Bool) -> (Front?, Reply) {
    var found: (app: XCUIApplication, id: String)?
    for id in [AppId.dev, AppId.settings] {
      let app = XCUIApplication(bundleIdentifier: id)
      if app.state == .runningForeground {
        found = (app, id)
        break
      }
    }
    guard let found else {
      return (
        nil,
        [
          "error": "refused: neither Musetric Dev nor Settings is in front",
          "foreground": foreground() ?? NSNull(),
        ]
      )
    }
    let root: XCUIElementSnapshot
    do {
      root = try found.app.snapshot()
    } catch {
      return (nil, ["error": "no snapshot of \(found.id): \(error)"])
    }
    let all = Screen.nodes(root)
    let screen = root.frame
    if checked,
      let refusal = Screen.promptRefusal(
        all, screen, systemPrompts: [.alert, .keyboard, .secureTextField],
        isOffLimits: Screen.isOffLimits)
    {
      return (nil, refusal)
    }
    return (Front(app: found.app, id: found.id, all: all, screen: screen), [:])
  }

  func elementRefusal(
    _ type: XCUIElement.ElementType, _ label: String, _ identifier: String, in app: String,
    toggle: Bool = false
  ) -> Reply? {
    if Screen.textInput.contains(type) {
      return ["error": "refused: \(Screen.typeName(type)) takes text"]
    }
    if Screen.isOffLimits(label) || Screen.isOffLimits(identifier) {
      return ["error": "refused: \"\(label)\" is off limits"]
    }
    if app == AppId.settings {
      let allowed = toggle ? Self.settingsToggles : Self.settingsTaps
      let back = !toggle && identifier.lowercased() == "backbutton"
      if !allowed.contains(label.lowercased()) && !back {
        return ["error": "refused: in Settings only \(allowed.sorted()) and the back button"]
      }
    }
    return nil
  }

  func tree(_ args: [String]) -> Reply {
    guard args.isEmpty else { return ["error": "usage: tree"] }
    let (found, refusal) = front(checked: false)
    guard let front = found else { return refusal }
    var rows: [[Any]] = []
    var parents: [String] = []
    var depths: [Int] = []
    for (node, depth) in zip(front.all, Screen.depthsOf(front.all)) {
      while depths.count > 0, let last = depths.last, last >= depth {
        depths.removeLast()
        parents.removeLast()
      }
      let inherited = parents.last ?? ""
      let named = !node.label.isEmpty || !node.identifier.isEmpty
      let repeated = node.label == inherited && node.identifier.isEmpty
      if node.elementType != .application, named, !repeated, Screen.visible(node.frame, in: front.screen),
        rows.count < 400
      {
        rows.append(Screen.row(node, front.screen))
      }
      depths.append(depth)
      parents.append(node.label.isEmpty ? inherited : node.label)
    }
    return [
      "app": front.id,
      "screen": [Screen.ints(front.screen)[2], Screen.ints(front.screen)[3]],
      "columns": ["type", "label", "identifier", "frame", "center", "value"],
      "elements": rows,
    ]
  }

  func tap(_ args: [String]) -> Reply {
    let label = args.joined(separator: " ")
    guard !label.isEmpty else { return ["error": "usage: tap LABEL"] }
    if Screen.isOffLimits(label) { return ["error": "refused: \"\(label)\" is off limits"] }
    let (found, refusal) = front(checked: true)
    guard let front = found else { return refusal }
    let named = NSPredicate(format: "label == %@ OR identifier == %@", label, label)
    let query = front.app.descendants(matching: .any).matching(named)
    for index in 0..<min(query.count, 30) {
      let element = query.element(boundBy: index)
      guard element.exists, element.isHittable else { continue }
      if let refusal = elementRefusal(
        element.elementType, element.label, element.identifier, in: front.id)
      {
        return refusal
      }
      let tapped = describe(element, front.screen)
      element.tap()
      return ["app": front.id, "tapped": tapped]
    }
    return ["error": "no hittable element labelled \"\(label)\" in \(front.id)"]
  }

  func tapAt(_ args: [String]) -> Reply {
    guard args.count == 2, let x = Double(args[0]), let y = Double(args[1]),
      (0...1).contains(x), (0...1).contains(y)
    else {
      return ["error": "usage: tapAt X Y, each from 0 to 1 of the screen"]
    }
    let (found, refusal) = front(checked: true)
    guard let front = found else { return refusal }
    let screen = front.screen
    let point = CGPoint(x: screen.minX + x * screen.width, y: screen.minY + y * screen.height)
    let area = screen.width * screen.height
    let under = front.all.filter {
      $0.elementType != .application && Screen.visible($0.frame, in: screen) && $0.frame.contains(point)
        && $0.frame.width * $0.frame.height < area * 0.4
    }
    for node in under where Screen.textInput.contains(node.elementType)
      || Screen.isOffLimits(node.label) || Screen.isOffLimits(node.identifier)
    {
      return ["error": "refused: \(Screen.typeName(node.elementType)) \"\(node.label)\" is there"]
    }
    let target = under.filter { !$0.label.isEmpty }.min {
      $0.frame.width * $0.frame.height < $1.frame.width * $1.frame.height
    }
    if front.id == AppId.settings {
      guard let target else {
        return ["error": "refused: in Settings only a labelled element of \(Self.settingsTaps.sorted())"]
      }
      if let refusal = elementRefusal(
        target.elementType, target.label, target.identifier, in: front.id)
      {
        return refusal
      }
    }
    front.app.coordinate(withNormalizedOffset: CGVector(dx: x, dy: y)).tap()
    let point2 = [Int(point.x.rounded()), Int(point.y.rounded())]
    return ["app": front.id, "point": point2, "under": target.map { Screen.row($0, screen) } ?? NSNull()]
  }

  func swipe(_ args: [String]) -> Reply {
    guard args.count == 1, ["up", "down", "left", "right"].contains(args[0]) else {
      return ["error": "usage: swipe up|down|left|right"]
    }
    let (found, refusal) = front(checked: true)
    guard let front = found else { return refusal }
    if front.id == AppId.settings {
      guard args[0] == "up" || args[0] == "down" else {
        return ["error": "refused: in Settings only swipe up or down"]
      }
      let center = CGPoint(x: front.screen.midX, y: front.screen.midY)
      let controls: Set<XCUIElement.ElementType> = [.slider, .switch, .toggle, .pickerWheel, .stepper]
      if front.all.contains(where: { controls.contains($0.elementType) && $0.frame.contains(center) }) {
        return ["error": "refused: a control is under the swipe"]
      }
    }
    switch args[0] {
    case "up": front.app.swipeUp()
    case "down": front.app.swipeDown()
    case "left": front.app.swipeLeft()
    default: front.app.swipeRight()
    }
    return ["app": front.id]
  }

  func toggle(_ args: [String]) -> Reply {
    guard args.count >= 2, let last = args.last, let wanted = ["on": true, "off": false][last] else {
      return ["error": "usage: toggle LABEL on|off"]
    }
    let label = args.dropLast().joined(separator: " ")
    if Screen.isOffLimits(label) { return ["error": "refused: \"\(label)\" is off limits"] }
    let (found, refusal) = front(checked: true)
    guard let front = found else { return refusal }
    let kinds = NSPredicate(
      format: "elementType == %@ OR elementType == %@",
      NSNumber(value: XCUIElement.ElementType.switch.rawValue),
      NSNumber(value: XCUIElement.ElementType.toggle.rawValue))
    let named = NSPredicate(format: "label == %@ OR identifier == %@", label, label)
    let query = front.app.descendants(matching: .any)
      .matching(NSCompoundPredicate(andPredicateWithSubpredicates: [kinds, named]))
    var switchElement: XCUIElement?
    for index in 0..<min(query.count, 10) {
      let element = query.element(boundBy: index)
      if element.exists && element.isHittable {
        switchElement = element
        break
      }
    }
    guard let element = switchElement else {
      return ["error": "no hittable switch labelled \"\(label)\" in \(front.id)"]
    }
    if let refusal = elementRefusal(
      .switch, element.label, element.identifier, in: front.id, toggle: true)
    {
      return refusal
    }
    guard let before = isOn(element.value) else {
      return ["error": "the switch \"\(label)\" shows no state"]
    }
    if before == wanted {
      return ["app": front.id, "before": state(before), "after": state(before)]
    }
    let inner = element.switches.firstMatch
    if inner.exists && inner.isHittable { inner.tap() } else { element.tap() }
    var after = waitForChange(element, from: before)
    if after == before {
      element.coordinate(withNormalizedOffset: CGVector(dx: 0.92, dy: 0.5)).tap()
      after = waitForChange(element, from: before)
    }
    var reply: Reply = [
      "app": front.id, "before": state(before), "after": after.map(state) ?? "unknown",
    ]
    if after != wanted { reply["error"] = "the switch did not turn \(state(wanted))" }
    return reply
  }

  func waitForChange(_ element: XCUIElement, from before: Bool) -> Bool? {
    var now: Bool? = before
    for _ in 0..<8 {
      Thread.sleep(forTimeInterval: 0.25)
      guard element.exists else { return nil }
      now = isOn(element.value)
      if now != before { return now }
    }
    return now
  }

  func isOn(_ value: Any?) -> Bool? {
    if let text = value as? String {
      switch text.lowercased() {
      case "1", "on", "true": return true
      case "0", "off", "false": return false
      default: return nil
      }
    }
    if let number = value as? NSNumber { return number.boolValue }
    return nil
  }

  func state(_ on: Bool) -> String { on ? "on" : "off" }

  static let cardButtons: Set<String> = ["Play", "Pause"]

  func card(_ args: [String]) -> Reply {
    guard args.isEmpty else { return ["error": "usage: card"] }
    guard let shot = springboardNodes() else { return ["error": "no snapshot of SpringBoard"] }
    let (all, screen) = shot
    guard let found = mediaCard(all, screen) else {
      return ["card": NSNull(), "foreground": foreground() ?? NSNull()]
    }
    return [
      "card": [
        "button": found.button.label,
        "frame": Screen.ints(found.frame),
        "columns": ["type", "label", "identifier", "frame", "value"],
        "elements": found.inside.map { cardRow($0) },
      ],
      "foreground": foreground() ?? NSNull(),
    ]
  }

  func cardTap(_ args: [String]) -> Reply {
    guard args.count == 1, Self.cardButtons.contains(args[0]) else {
      return ["error": "usage: cardTap Play|Pause"]
    }
    if let refusal = springboardRefusal() { return refusal }
    guard let shot = springboardNodes() else { return ["error": "no snapshot of SpringBoard"] }
    let (all, screen) = shot
    guard let found = mediaCard(all, screen) else { return ["error": "no media card on screen"] }
    guard found.button.label == args[0] else {
      return ["error": "the card shows \(found.button.label), not \(args[0])", "button": found.button.label]
    }
    let system = XCUIApplication(bundleIdentifier: AppId.springboard)
    let query = system.buttons.matching(NSPredicate(format: "label == %@", args[0]))
    for index in 0..<min(query.count, 10) {
      let element = query.element(boundBy: index)
      guard element.exists, element.frame == found.button.frame else { continue }
      element.tap()
      return ["tapped": args[0], "frame": Screen.ints(found.button.frame)]
    }
    return ["error": "the card's \(args[0]) button cannot be reached"]
  }

  func controlCenter(_ args: [String]) -> Reply {
    if args.first == "first" || args.first == "page" { return controlCenterPage(args) }
    return pullDown("controlCenter", 0.92, 0.15...0.35, 0.3, args)
  }

  static let velocities: [String: XCUIGestureVelocity] = ["fast": .fast, "default": .default, "slow": .slow]

  func pullDown(
    _ name: String, _ x: CGFloat, _ ends: ClosedRange<CGFloat>, _ defaultEnd: CGFloat, _ args: [String]
  ) -> Reply {
    let usage: Reply = [
      "error": "usage: \(name) open [END \(ends.lowerBound) to \(ends.upperBound)] [fast|default|slow] | close"
    ]
    guard let action = args.first, ["open", "close"].contains(action), args.count <= 3 else { return usage }
    if let refusal = springboardRefusal() { return refusal }
    if action == "close" {
      guard args.count == 1 else { return usage }
      XCUIDevice.shared.press(.home)
      return [name: "close"]
    }
    var end = defaultEnd
    var speed = "fast"
    for arg in args.dropFirst() {
      if let value = Double(arg) {
        guard ends.contains(CGFloat(value)) else { return usage }
        end = CGFloat(value)
      } else if Self.velocities[arg] != nil {
        speed = arg
      } else {
        return usage
      }
    }
    if let refusal = phoneRefusal() { return refusal }
    let system = XCUIApplication(bundleIdentifier: AppId.springboard)
    let start = system.coordinate(withNormalizedOffset: CGVector(dx: x, dy: 0))
    let stop = system.coordinate(withNormalizedOffset: CGVector(dx: x, dy: end))
    start.press(
      forDuration: 0.05, thenDragTo: stop, withVelocity: Self.velocities[speed]!, thenHoldForDuration: 0)
    return [name: "open", "end": Double(end), "velocity": speed]
  }

  func controlCenterPage(_ args: [String]) -> Reply {
    let usage: Reply = ["error": "usage: controlCenter first | controlCenter page K"]
    var wanted = 1
    if args[0] == "page" {
      guard args.count == 2, let value = Int(args[1]), value >= 1 else { return usage }
      wanted = value
    } else if args.count != 1 {
      return usage
    }
    if let refusal = springboardRefusal() { return refusal }
    guard let shot = springboardNodes() else { return ["error": "no snapshot of SpringBoard"] }
    let (all, screen) = shot
    guard all.contains(where: { $0.identifier == "cc-root-folder-view" && Screen.visible($0.frame, in: screen) })
    else { return ["error": "Control Center is not open"] }
    guard
      let dots = all.first(where: {
        $0.elementType == .pageIndicator && Screen.visible($0.frame, in: screen)
          && $0.frame.minX > screen.width * 0.8 && $0.frame.height > $0.frame.width
      })
    else { return ["error": "no page dots of Control Center"] }
    let value = dots.value.map { String(describing: $0) } ?? ""
    let numbers = value.matches(of: /\d+/).compactMap { Int($0.output) }
    guard numbers.count == 2, numbers[1] >= 1, (1...numbers[1]).contains(numbers[0]) else {
      return ["error": "the page dots say \"\(value.prefix(40))\"", "frame": Screen.ints(dots.frame)]
    }
    let (shown, count) = (numbers[0], numbers[1])
    guard wanted <= count else { return ["error": "Control Center has \(count) pages", "page": shown] }
    if wanted == shown { return ["page": shown, "pages": count] }
    let dot = { (page: Int) -> XCUICoordinate in
      let y = dots.frame.minY + dots.frame.height * (CGFloat(page) - 0.5) / CGFloat(count)
      return XCUIApplication(bundleIdentifier: AppId.springboard)
        .coordinate(withNormalizedOffset: .zero)
        .withOffset(CGVector(dx: dots.frame.midX, dy: y))
    }
    dot(shown).press(forDuration: 0.3, thenDragTo: dot(wanted), withVelocity: .slow, thenHoldForDuration: 0.2)
    return ["from": shown, "to": wanted, "pages": count, "dots": Screen.ints(dots.frame)]
  }

  func springboardShape(_ args: [String]) -> Reply {
    guard args.isEmpty else { return ["error": "usage: springboard"] }
    guard let shot = springboardNodes() else { return ["error": "no snapshot of SpringBoard"] }
    let (all, screen) = shot
    var rows: [[Any]] = []
    for (node, depth) in zip(all, Screen.depthsOf(all)) where rows.count < 600 {
      guard Screen.visible(node.frame, in: screen), !node.identifier.isEmpty || node.elementType == .button
        || node.elementType == .slider
      else { continue }
      let shown = Self.mediaLabels.contains(node.label) || Self.isTime(node.label) ? node.label : ""
      let masked = node.identifier.contains(" ") || node.elementType == .icon
      let identifier = masked ? "text(\(node.identifier.count))" : String(node.identifier.prefix(80))
      var row: [Any] = [depth, Screen.typeName(node.elementType), identifier, shown, Screen.ints(node.frame)]
      if node.elementType == .pageIndicator, let value = node.value {
        row.append(String(String(describing: value).prefix(30)))
      }
      rows.append(row)
    }
    return ["columns": ["depth", "type", "identifier", "media label", "frame"], "elements": rows]
  }

  func springboardNodes() -> ([XCUIElementSnapshot], CGRect)? {
    guard let root = try? XCUIApplication(bundleIdentifier: AppId.springboard).snapshot() else { return nil }
    return (Screen.nodes(root), root.frame)
  }

  func springboardRefusal() -> Reply? {
    guard let shot = springboardNodes() else { return ["error": "no snapshot of SpringBoard"] }
    let (all, screen) = shot
    let prompts: Set<XCUIElement.ElementType> = [.alert, .keyboard, .secureTextField, .key]
    let titles = ["enter passcode", "enter iphone passcode", "passcode", "password", "touch id or enter", "face id or enter"]
    var digitKeys = 0
    for node in all where Screen.visible(node.frame, in: screen) {
      if prompts.contains(node.elementType) {
        return ["error": "refused: \(Screen.typeName(node.elementType)) on screen"]
      }
      let label = node.label.lowercased()
      if node.elementType == .staticText, titles.contains(where: { label.hasPrefix($0) }) {
        return ["error": "refused: a passcode or password screen"]
      }
      if node.elementType == .button, let first = label.first, first.isNumber { digitKeys += 1 }
    }
    if digitKeys >= 6 { return ["error": "refused: a keypad on screen"] }
    return nil
  }

  struct Card {
    let button: XCUIElementSnapshot
    let frame: CGRect
    let inside: [XCUIElementSnapshot]
  }

  static func isTime(_ text: String) -> Bool {
    text.range(of: #"^[-\x{2212}]?\d{1,2}:\d{2}(:\d{2})?$"#, options: .regularExpression) != nil
  }

  func mediaCard(_ all: [XCUIElementSnapshot], _ screen: CGRect) -> Card? {
    let depths = Screen.depthsOf(all)
    for (index, node) in all.enumerated()
    where node.elementType == .button && Self.cardButtons.contains(node.label)
      && Screen.visible(node.frame, in: screen)
    {
      var depth = depths[index]
      var at = index
      var withText: Card?
      while at > 0 {
        at -= 1
        guard depths[at] < depth else { continue }
        depth = depths[at]
        let frame = all[at].frame
        if frame.height > screen.height * 0.5 { break }
        var inside: [XCUIElementSnapshot] = []
        var next = at + 1
        while next < all.count, depths[next] > depths[at] {
          inside.append(all[next])
          next += 1
        }
        let card = Card(button: node, frame: frame, inside: inside.filter { Screen.visible($0.frame, in: screen) })
        if inside.contains(where: { $0.elementType == .slider || Self.isTime($0.label) }) { return card }
        if withText == nil, inside.contains(where: { $0.elementType == .staticText && !$0.label.isEmpty }) {
          withText = card
        }
      }
      if let withText { return withText }
    }
    return nil
  }

  static let mediaLabels: Set<String> = [
    "Play", "Pause", "Previous Track", "Next Track", "Previous", "Next", "Skip Back", "Skip Forward",
    "Rewind", "Fast Forward", "AirPlay", "Routes", "Track Position", "Stop",
  ]

  func cardRow(_ node: XCUIElementSnapshot) -> [Any] {
    let label: String
    if Self.mediaLabels.contains(node.label) || Self.isTime(node.label) || node.label.isEmpty {
      label = node.label
    } else if node.label.hasPrefix("Skip"), node.label.count <= 30 {
      label = node.label
    } else {
      label = "text(\(node.label.count))"
    }
    var value = ""
    if node.elementType == .slider || node.elementType == .progressIndicator, let raw = node.value {
      value = String(String(describing: raw).prefix(40))
    }
    let identifier = node.identifier.contains(" ") ? "text(\(node.identifier.count))" : String(node.identifier.prefix(60))
    return [Screen.typeName(node.elementType), label, identifier, Screen.ints(node.frame), value]
  }

  func describe(_ element: XCUIElement, _ screen: CGRect) -> [Any] {
    [Screen.typeName(element.elementType), element.label, element.identifier, Screen.ints(element.frame)]
  }
}
