import AVFoundation
import Foundation

struct MIDIEvent: Decodable {
    let frame: AVAudioFramePosition
    let bytes: [UInt8]
}

struct RenderJob: Decodable {
    let frames: AVAudioFramePosition
    let events: [MIDIEvent]
}

func render(instrument: URL, job: RenderJob, output: URL) throws {
    let engine = AVAudioEngine()
    let sampler = AVAudioUnitSampler()
    let format = AVAudioFormat(standardFormatWithSampleRate: 44_100, channels: 2)!
    let blockSize: AVAudioFrameCount = 1024
    engine.attach(sampler)
    engine.connect(sampler, to: engine.mainMixerNode, format: format)
    try sampler.loadInstrument(at: instrument)
    try engine.enableManualRenderingMode(.offline, format: format, maximumFrameCount: blockSize)
    try engine.start()
    defer { engine.stop() }

    let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: blockSize)!
    let file = try AVAudioFile(forWriting: output, settings: format.settings)
    var events = job.events.makeIterator()
    var next = events.next()
    while engine.manualRenderingSampleTime < job.frames {
        let position = engine.manualRenderingSampleTime
        while let event = next, event.frame <= position {
            switch event.bytes.count {
            case 2:
                sampler.sendMIDIEvent(event.bytes[0], data1: event.bytes[1])
            case 3:
                sampler.sendMIDIEvent(event.bytes[0], data1: event.bytes[1], data2: event.bytes[2])
            default:
                throw CocoaError(.fileReadCorruptFile)
            }
            next = events.next()
        }
        let boundary = min(next?.frame ?? job.frames, job.frames)
        let frames = AVAudioFrameCount(min(Int64(blockSize), boundary - position))
        let status = try engine.renderOffline(frames, to: buffer)
        guard status == .success, buffer.frameLength > 0 else {
            throw CocoaError(.fileWriteUnknown)
        }
        try file.write(from: buffer)
    }
}

do {
    let args = CommandLine.arguments
    guard args.count == 4 else {
        throw CocoaError(.fileReadInvalidFileName)
    }
    let data = try Data(contentsOf: URL(fileURLWithPath: args[2]))
    let job = try JSONDecoder().decode(RenderJob.self, from: data)
    try render(instrument: URL(fileURLWithPath: args[1]), job: job, output: URL(fileURLWithPath: args[3]))
} catch {
    FileHandle.standardError.write(Data("Apple sampler: \(error)\n".utf8))
    exit(1)
}
