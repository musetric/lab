import XCTest

@MainActor
enum Screen {
  static let offLimits = [
    "passcode", "password", "face id", "touch id", "apple account", "apple id", "icloud",
    "sign in", "sign out", "wallet", "apple pay", "payment", "purchase", "buy", "subscri",
    "erase", "reset", "delete", "remove", "clear", "restore", "transfer", "find my",
    "emergency", "keychain", "airplane", "developer mode", "lockdown mode", "stolen device",
    "software update", "update now", "install now", "shut down", "restart", "power off",
  ]
  static let textInput: Set<XCUIElement.ElementType> = [
    .textField, .secureTextField, .searchField, .textView, .key, .keyboard,
  ]

  static func isOffLimits(_ text: String) -> Bool {
    let lower = text.lowercased()
    return offLimits.contains { lower.contains($0) }
  }

  static func promptRefusal(
    _ all: [XCUIElementSnapshot], _ screen: CGRect, systemPrompts: Set<XCUIElement.ElementType>,
    isOffLimits: (String) -> Bool
  ) -> Reply? {
    if let bar = all.first(where: { $0.elementType == .navigationBar }),
      isOffLimits(bar.identifier) || isOffLimits(bar.label)
    {
      return ["error": "refused: the screen \"\(bar.identifier)\" is off limits"]
    }
    let typing = all.contains {
      ($0.elementType == .keyboard || $0.elementType == .secureTextField)
        && visible($0.frame, in: screen)
    }
    if typing {
      return ["error": "refused: a keyboard or a password field is on screen"]
    }
    if let system = try? XCUIApplication(bundleIdentifier: AppId.springboard).snapshot(),
      nodes(system).contains(where: { systemPrompts.contains($0.elementType) })
    {
      return ["error": "refused: a system prompt is on screen"]
    }
    return nil
  }

  static func nodes(_ root: XCUIElementSnapshot) -> [XCUIElementSnapshot] {
    var result: [XCUIElementSnapshot] = []
    var stack = [root]
    while let node = stack.popLast(), result.count < 5000 {
      result.append(node)
      stack.append(contentsOf: node.children.reversed())
    }
    return result
  }

  static func depthsOf(_ all: [XCUIElementSnapshot]) -> [Int] {
    guard let root = all.first else { return [] }
    var result: [Int] = []
    var stack: [(XCUIElementSnapshot, Int)] = [(root, 0)]
    while let item = stack.popLast(), result.count < all.count {
      result.append(item.1)
      for child in item.0.children.reversed() { stack.append((child, item.1 + 1)) }
    }
    return result
  }

  static func visible(_ frame: CGRect, in screen: CGRect) -> Bool {
    frame.minX.isFinite && frame.minY.isFinite && frame.width.isFinite && frame.height.isFinite
      && frame.width > 0 && frame.height > 0 && frame.intersects(screen)
  }

  static func ints(_ frame: CGRect) -> [Int] {
    [frame.minX, frame.minY, frame.width, frame.height].map {
      $0.isFinite ? Int(max(-100_000, min(100_000, $0)).rounded()) : 0
    }
  }

  static func row(_ node: XCUIElementSnapshot, _ screen: CGRect) -> [Any] {
    let frame = node.frame
    let width = screen.width > 0 ? screen.width : 1
    let height = screen.height > 0 ? screen.height : 1
    let center = [(frame.midX - screen.minX) / width, (frame.midY - screen.minY) / height].map {
      $0.isFinite ? Double((max(-10, min(10, $0)) * 1000).rounded()) / 1000 : 0
    }
    var value = ""
    if !textInput.contains(node.elementType), let raw = node.value {
      value = String(String(describing: raw).prefix(40))
    }
    return [
      typeName(node.elementType), String(node.label.prefix(80)),
      String(node.identifier.prefix(80)), ints(frame), center, value,
    ]
  }

  static func typeName(_ type: XCUIElement.ElementType) -> String {
    switch type {
    case .button: return "button"
    case .cell: return "cell"
    case .staticText: return "text"
    case .switch: return "switch"
    case .toggle: return "toggle"
    case .link: return "link"
    case .image: return "image"
    case .icon: return "icon"
    case .navigationBar: return "navbar"
    case .tabBar: return "tabbar"
    case .tab: return "tab"
    case .toolbar: return "toolbar"
    case .searchField: return "search"
    case .textField: return "field"
    case .secureTextField: return "secure"
    case .textView: return "textview"
    case .slider: return "slider"
    case .segmentedControl: return "segmented"
    case .picker: return "picker"
    case .pickerWheel: return "wheel"
    case .stepper: return "stepper"
    case .alert: return "alert"
    case .sheet: return "sheet"
    case .keyboard: return "keyboard"
    case .key: return "key"
    case .webView: return "web"
    case .table: return "table"
    case .collectionView: return "collection"
    case .scrollView: return "scroll"
    case .window: return "window"
    case .group: return "group"
    case .menuItem: return "menuitem"
    case .progressIndicator: return "progress"
    case .activityIndicator: return "activity"
    case .pageIndicator: return "pages"
    case .other: return "other"
    default: return "type\(type.rawValue)"
    }
  }
}
