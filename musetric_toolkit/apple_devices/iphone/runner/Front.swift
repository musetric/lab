import XCTest

enum AppId {
  static let dev = "com.musetric.client.dev"
  static let settings = "com.apple.Preferences"
  static let springboard = "com.apple.springboard"
}

struct Front {
  let app: XCUIApplication
  let id: String
  let all: [XCUIElementSnapshot]
  let screen: CGRect
}
