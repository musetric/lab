import AVFoundation
import CallKit
import SwiftUI
import UIKit
import os

@main
struct BenchApp: App {
  @State private var bench = Bench()

  var body: some Scene {
    WindowGroup {
      Text(bench.state)
        .font(.title3)
        .multilineTextAlignment(.center)
        .padding()
        .accessibilityIdentifier("state")
        .onAppear { bench.start(Array(CommandLine.arguments.dropFirst())) }
    }
  }
}

@Observable
@MainActor
final class Bench: NSObject, CXProviderDelegate {
  var state = "Musetric Bench: idle"
  private let log = Logger(subsystem: Bundle.main.bundleIdentifier ?? "Interrupter", category: "bench")
  private var started = false
  private var engine: AVAudioEngine?
  private var provider: CXProvider?
  private let calls = CXCallController()
  private var background: UIBackgroundTaskIdentifier = .invalid

  func say(_ text: String) {
    state = "Musetric Bench: \(text)"
    log.notice("BENCH \(text, privacy: .public)")
  }

  func start(_ arguments: [String]) {
    guard !started else { return }
    started = true
    let numbers = arguments.dropFirst().compactMap { Double($0) }
    switch (arguments.first, numbers.count) {
    case ("play", 1) where (1...120).contains(numbers[0]):
      play(seconds: numbers[0])
    case ("call", 2) where (0...15).contains(numbers[0]) && (1...10).contains(numbers[1]):
      call(after: numbers[0], ring: numbers[1])
    case (nil, _):
      say("idle (play SECONDS or call AFTER RING)")
    default:
      say("refused \(arguments.joined(separator: " ")): play SECONDS (1 to 120) or call AFTER RING (0 to 15, 1 to 10)")
    }
  }

  func play(seconds: Double) {
    let session = AVAudioSession.sharedInstance()
    do {
      try session.setCategory(.playback, mode: .default, options: [])
      try session.setActive(true)
    } catch {
      say("play: no session: \(error)")
      return
    }
    let engine = AVAudioEngine()
    let rate = engine.outputNode.outputFormat(forBus: 0).sampleRate
    let format = AVAudioFormat(standardFormatWithSampleRate: rate > 0 ? rate : 48000, channels: 1)
    var phase = 0.0
    let step = 2 * Double.pi * 523.25 / (rate > 0 ? rate : 48000)
    let source = AVAudioSourceNode(format: format!) { _, _, frames, buffers in
      let list = UnsafeMutableAudioBufferListPointer(buffers)
      for buffer in list {
        let samples = buffer.mData!.assumingMemoryBound(to: Float.self)
        var local = phase
        for index in 0..<Int(frames) {
          samples[index] = Float(0.1 * sin(local))
          local += step
        }
        if buffer.mData == list[0].mData { phase = local.truncatingRemainder(dividingBy: 2 * Double.pi) }
      }
      return noErr
    }
    engine.attach(source)
    engine.connect(source, to: engine.mainMixerNode, format: format)
    do {
      try engine.start()
    } catch {
      say("play: the engine did not start: \(error)")
      return
    }
    self.engine = engine
    say("playing a 523 Hz tone for \(Int(seconds)) s")
    Task { @MainActor in
      try? await Task.sleep(for: .seconds(seconds))
      self.engine?.stop()
      self.engine = nil
      try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
      self.say("stopped; the others were told they may go on")
    }
  }

  func call(after: Double, ring: Double) {
    let configuration = CXProviderConfiguration()
    configuration.supportsVideo = false
    configuration.maximumCallGroups = 1
    configuration.maximumCallsPerCallGroup = 1
    configuration.supportedHandleTypes = [.generic]
    configuration.includesCallsInRecents = false
    configuration.ringtoneSound = "bench-ring.caf"
    let provider = CXProvider(configuration: configuration)
    provider.setDelegate(self, queue: nil)
    self.provider = provider
    background = UIApplication.shared.beginBackgroundTask(withName: "bench call") { [weak self] in
      Task { @MainActor in self?.endBackground("the background time ran out") }
    }
    say("a call rings in \(Int(after)) s and is declined \(Int(ring)) s later")
    let id = UUID()
    Task { @MainActor in
      try? await Task.sleep(for: .seconds(after))
      let update = CXCallUpdate()
      update.remoteHandle = CXHandle(type: .generic, value: "Musetric Bench")
      update.localizedCallerName = "Musetric Bench"
      update.hasVideo = false
      do {
        try await provider.reportNewIncomingCall(with: id, update: update)
        self.say("ringing")
      } catch {
        self.say("the call was refused: \(error)")
        self.endBackground("no call")
        return
      }
      try? await Task.sleep(for: .seconds(ring))
      do {
        try await self.calls.request(CXTransaction(action: CXEndCallAction(call: id)))
        self.say("declined")
      } catch {
        provider.reportCall(with: id, endedAt: Date(), reason: .unanswered)
        self.say("ended as unanswered: \(error)")
      }
      self.endBackground("done")
    }
  }

  private func endBackground(_ why: String) {
    guard background != .invalid else { return }
    UIApplication.shared.endBackgroundTask(background)
    background = .invalid
    say("call \(why)")
  }

  nonisolated func providerDidReset(_ provider: CXProvider) {
    Task { @MainActor in self.say("CallKit reset") }
  }

  nonisolated func provider(_ provider: CXProvider, perform action: CXAnswerCallAction) {
    action.fulfill()
    Task { @MainActor in self.say("answered on the phone; it is declined next") }
  }

  nonisolated func provider(_ provider: CXProvider, perform action: CXEndCallAction) {
    action.fulfill()
  }

  nonisolated func provider(_ provider: CXProvider, didActivate audioSession: AVAudioSession) {
    Task { @MainActor in self.say("CallKit activated its audio session") }
  }
}
