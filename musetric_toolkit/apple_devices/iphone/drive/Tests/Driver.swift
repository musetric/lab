import XCTest

final class Drive: XCTestCase {
  @MainActor
  func testDrive() {
    continueAfterFailure = true
    let env = ProcessInfo.processInfo.environment
    let seconds = min(Double(env["DRIVE_SECONDS"] ?? "3600") ?? 3600, 21600)
    let idle = Double(env["DRIVE_IDLE"] ?? "900") ?? 900
    let start = Date()
    let channel = CommandChannel()
    let driver = Driver(channel)
    print("DRIVE started for \(Int(seconds)) s, idle limit \(Int(idle)) s")
    var nextLine = 0.0
    while !driver.stopped {
      let elapsed = Date().timeIntervalSince(start)
      if elapsed >= seconds { print("DRIVE time is up"); break }
      if Date().timeIntervalSince(channel.lastCommand) >= idle { print("DRIVE idle for \(Int(idle)) s"); break }
      if elapsed >= nextLine {
        print("DRIVE \(Int(elapsed)) s, thermal \(ProcessInfo.processInfo.thermalState.rawValue)")
        nextLine = (elapsed / 60).rounded(.down) * 60 + 60
      }
      if let exception = CatchException({ channel.poll(driver.run) }) { print("COMMAND failed: \(exception)") }
      Thread.sleep(forTimeInterval: 0.2)
    }
    if driver.turned { XCUIDevice.shared.orientation = .portrait }
    print("DRIVE done")
  }
}

@MainActor
final class Driver {
  static let interrupter = Bundle.main.bundleIdentifier?
    .split(separator: ".").dropLast(2).joined(separator: ".").appending(".Interrupter")
  static let apps = [AppId.dev, interrupter].compactMap { $0 }

  let channel: CommandChannel
  var stopped = false
  var turned = false

  init(_ channel: CommandChannel) {
    self.channel = channel
  }

  func run(_ name: String, _ args: [String]) -> Reply {
    switch name {
    case "ping": return ping(args)
    case "tree": return tree(args)
    case "tap": return tap(args)
    case "tapAt": return tapAt(args)
    case "press": return press(args)
    case "drag": return drag(args)
    case "pinch": return pinch(args)
    case "turn": return turn(args)
    case "wait": return wait(args)
    case "screenshot": return screenshot(args)
    case "stop":
      stopped = true
      return ["stopping": true]
    default: return ["error": "unknown command \(name)"]
    }
  }

  func foreground() -> String? {
    Self.apps.first { XCUIApplication(bundleIdentifier: $0).state == .runningForeground }
  }

  func ping(_ args: [String]) -> Reply {
    guard args.isEmpty else { return ["error": "usage: ping"] }
    return ["foreground": foreground() ?? NSNull(), "allowed": Self.apps]
  }

  func front(checked: Bool) -> (Front?, Reply) {
    guard let id = foreground() else {
      return (nil, ["error": "refused: none of \(Self.apps) is in front"])
    }
    let app = XCUIApplication(bundleIdentifier: id)
    let root: XCUIElementSnapshot
    do {
      root = try app.snapshot()
    } catch {
      return (nil, ["error": "no snapshot of \(id): \(error)"])
    }
    let all = Screen.nodes(root)
    let screen = root.frame
    if checked {
      if all.contains(where: { $0.elementType == .alert }) {
        return (nil, ["error": "refused: an alert of the app is on screen"])
      }
      if let refusal = Screen.promptRefusal(
        all, screen, systemPrompts: [.alert, .sheet, .keyboard, .secureTextField],
        isOffLimits: Self.isOffLimits)
      {
        return (nil, refusal)
      }
    }
    return (Front(app: app, id: id, all: all, screen: screen), [:])
  }

  func point(_ front: Front, _ x: Double, _ y: Double) -> (XCUICoordinate?, Reply) {
    guard (0...1).contains(x), (0...1).contains(y) else { return (nil, ["error": "a point is 0 to 1 of the screen"]) }
    let screen = front.screen
    let at = CGPoint(x: screen.minX + x * screen.width, y: screen.minY + y * screen.height)
    let area = screen.width * screen.height
    let under = front.all.filter {
      $0.elementType != .application && Screen.visible($0.frame, in: screen) && $0.frame.contains(at)
        && $0.frame.width * $0.frame.height < area * 0.4
    }
    for node in under
    where Screen.textInput.contains(node.elementType) || Self.isOffLimits(node.label) || Self.isOffLimits(node.identifier) {
      return (nil, ["error": "refused: \(Screen.typeName(node.elementType)) \"\(node.label)\" is at \(x), \(y)"])
    }
    return (front.app.coordinate(withNormalizedOffset: CGVector(dx: x, dy: y)), ["point": [x, y]])
  }

  func tree(_ args: [String]) -> Reply {
    guard args.isEmpty else { return ["error": "usage: tree"] }
    let (found, refusal) = front(checked: false)
    guard let front = found else { return refusal }
    let rows = front.all.filter {
      $0.elementType != .application && (!$0.label.isEmpty || !$0.identifier.isEmpty) && Screen.visible($0.frame, in: front.screen)
    }.prefix(400).map { Screen.row($0, front.screen) }
    return [
      "app": front.id, "screen": [Int(front.screen.width), Int(front.screen.height)],
      "columns": ["type", "label", "identifier", "frame", "center", "value"], "elements": Array(rows),
    ]
  }

  func tap(_ args: [String]) -> Reply {
    let label = args.joined(separator: " ")
    guard !label.isEmpty else { return ["error": "usage: tap LABEL"] }
    if Self.isOffLimits(label) { return ["error": "refused: \"\(label)\" is off limits"] }
    let (found, refusal) = front(checked: true)
    guard let front = found else { return refusal }
    let query = front.app.descendants(matching: .any).matching(
      NSPredicate(format: "label == %@ OR identifier == %@", label, label))
    for index in 0..<min(query.count, 30) {
      let element = query.element(boundBy: index)
      guard element.exists, element.isHittable else { continue }
      if Screen.textInput.contains(element.elementType) { return ["error": "refused: \"\(label)\" takes text"] }
      let tapped = [element.label, element.identifier, Screen.ints(element.frame)] as [Any]
      element.tap()
      return ["app": front.id, "tapped": tapped]
    }
    return ["error": "no hittable element labelled \"\(label)\" in \(front.id)"]
  }

  func tapAt(_ args: [String]) -> Reply {
    guard args.count == 2, let x = Double(args[0]), let y = Double(args[1]) else { return ["error": "usage: tapAt X Y"] }
    let (found, refusal) = front(checked: true)
    guard let front = found else { return refusal }
    let (at, why) = point(front, x, y)
    guard let at else { return why }
    at.tap()
    return ["app": front.id, "point": [x, y]]
  }

  func press(_ args: [String]) -> Reply {
    guard args.count == 3, let x = Double(args[0]), let y = Double(args[1]), let seconds = Double(args[2]),
      (0.05...10).contains(seconds)
    else { return ["error": "usage: press X Y SECONDS (0.05 to 10)"] }
    let (found, refusal) = front(checked: true)
    guard let front = found else { return refusal }
    let (at, why) = point(front, x, y)
    guard let at else { return why }
    at.press(forDuration: seconds)
    return ["app": front.id, "point": [x, y], "seconds": seconds]
  }

  func drag(_ args: [String]) -> Reply {
    guard args.count == 7, let x1 = Double(args[0]), let y1 = Double(args[1]), let x2 = Double(args[2]),
      let y2 = Double(args[3]), let hold = Double(args[4]), let after = Double(args[6]),
      (0...10).contains(hold), (0...10).contains(after)
    else { return ["error": "usage: drag X1 Y1 X2 Y2 HOLD VELOCITY AFTER"] }
    let velocity: XCUIGestureVelocity
    switch args[5] {
    case "slow": velocity = .slow
    case "default": velocity = .default
    case "fast": velocity = .fast
    default:
      guard let speed = Double(args[5]), (50...5000).contains(speed) else {
        return ["error": "VELOCITY is slow, default, fast or 50 to 5000 points a second"]
      }
      velocity = XCUIGestureVelocity(rawValue: CGFloat(speed))
    }
    let (found, refusal) = front(checked: true)
    guard let front = found else { return refusal }
    let (from, whyFrom) = point(front, x1, y1)
    guard let from else { return whyFrom }
    let (to, whyTo) = point(front, x2, y2)
    guard let to else { return whyTo }
    from.press(forDuration: max(hold, 0.01), thenDragTo: to, withVelocity: velocity, thenHoldForDuration: after)
    return ["app": front.id, "from": [x1, y1], "to": [x2, y2], "hold": hold, "velocity": args[5], "after": after]
  }

  func pinch(_ args: [String]) -> Reply {
    guard args.count == 3, let scale = Double(args[1]), let velocity = Double(args[2]), (0.2...5).contains(scale),
      (scale > 1) == (velocity > 0), velocity != 0, abs(velocity) <= 20
    else { return ["error": "usage: pinch web|LABEL SCALE VELOCITY"] }
    let (found, refusal) = front(checked: true)
    guard let front = found else { return refusal }
    let target: XCUIElement
    if args[0] == "web" {
      target = front.app.webViews.firstMatch
    } else {
      if Self.isOffLimits(args[0]) { return ["error": "refused: \"\(args[0])\" is off limits"] }
      target = front.app.descendants(matching: .any).matching(
        NSPredicate(format: "label == %@ OR identifier == %@", args[0], args[0])
      ).firstMatch
    }
    guard target.exists, target.isHittable else { return ["error": "no hittable \(args[0]) in \(front.id)"] }
    if Screen.textInput.contains(target.elementType) { return ["error": "refused: \(args[0]) takes text"] }
    target.pinch(withScale: CGFloat(scale), velocity: CGFloat(velocity))
    return ["app": front.id, "target": args[0], "frame": Screen.ints(target.frame), "scale": scale, "velocity": velocity]
  }

  func turn(_ args: [String]) -> Reply {
    let ways: [String: UIDeviceOrientation] = ["portrait": .portrait, "left": .landscapeLeft, "right": .landscapeRight]
    guard args.count == 1, let way = ways[args[0]] else { return ["error": "usage: turn portrait|left|right"] }
    guard let id = foreground() else { return ["error": "refused: none of \(Self.apps) is in front"] }
    XCUIDevice.shared.orientation = way
    turned = way != .portrait
    Thread.sleep(forTimeInterval: 1.5)
    return ["app": id, "turned": args[0], "device": XCUIDevice.shared.orientation.rawValue, "frame": Screen.ints(XCUIApplication(bundleIdentifier: id).frame)]
  }

  func wait(_ args: [String]) -> Reply {
    guard args.count >= 2, let seconds = Double(args.last ?? ""), (0.5...120).contains(seconds) else {
      return ["error": "usage: wait LABEL SECONDS"]
    }
    let label = args.dropLast().joined(separator: " ")
    let (found, refusal) = front(checked: false)
    guard let front = found else { return refusal }
    let element = front.app.descendants(matching: .any).matching(
      NSPredicate(format: "label == %@ OR identifier == %@", label, label)
    ).firstMatch
    let started = Date()
    let there = element.waitForExistence(timeout: seconds)
    return ["app": front.id, "label": label, "found": there, "after": Date().timeIntervalSince(started)]
  }

  func screenshot(_ args: [String]) -> Reply {
    guard args.isEmpty else { return ["error": "usage: screenshot"] }
    guard foreground() != nil else { return ["error": "refused: none of \(Self.apps) is in front"] }
    return channel.saveScreenshot()
  }

  static func isOffLimits(_ text: String) -> Bool {
    let lower = text.lowercased()
    return Screen.isOffLimits(text) || lower.contains("allow")
      || lower.split(whereSeparator: { !$0.isLetter }).contains("ok")
  }
}
