import UIKit
import XCTest

final class PhoneCheck: XCTestCase {
  let settings = XCUIApplication(bundleIdentifier: "com.apple.Preferences")

  override func setUp() {
    continueAfterFailure = true
  }

  func attach() {
    _ = settings.wait(for: .runningForeground, timeout: 10)
    sleep(1)
  }

  func dump(_ tag: String) {
    for line in settings.debugDescription.split(separator: "\n") {
      print("CHECK \(tag) | \(line.trimmingCharacters(in: .whitespaces))")
    }
  }

  func row(_ label: String) -> XCUIElement {
    settings.descendants(matching: .any).matching(NSPredicate(
      format: "label BEGINSWITH %@ AND (elementType == %d OR elementType == %d)",
      label, XCUIElement.ElementType.cell.rawValue, XCUIElement.ElementType.button.rawValue
    )).firstMatch
  }

  func scrollTo(_ label: String) -> XCUIElement? {
    for _ in 0..<12 {
      let found = row(label)
      if found.exists && found.isHittable { return found }
      settings.swipeUp(velocity: .slow)
    }
    return nil
  }

  func open(_ label: String, _ tag: String) {
    guard let found = scrollTo(label) else {
      print("CHECK \(tag) | not found: \(label)")
      return
    }
    found.tap()
    sleep(2)
    dump(tag)
    settings.navigationBars.buttons.firstMatch.tap()
    sleep(1)
  }

  func testDevice() {
    print("CHECK device | lowPower | \(ProcessInfo.processInfo.isLowPowerModeEnabled)")
    print("CHECK device | thermal | \(ProcessInfo.processInfo.thermalState.rawValue)")
    print("CHECK device | brightness | \(UIScreen.main.brightness)")
  }

  func testSafari() {
    attach()
    open("Microphone", "safari-microphone")
    open("Camera", "safari-camera")
    XCUIDevice.shared.press(.home)
  }

  func testUpdates() {
    attach()
    open("Automatic Updates", "updates")
    XCUIDevice.shared.press(.home)
  }

  func testFocus() {
    attach()
    dump("focus")
    XCUIDevice.shared.press(.home)
  }
}
