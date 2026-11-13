# Voice Agent (_Restaurant_)

Build in different milestones, not all at once. Each one delivers something independently testable before moving to the next.

## Phase 1-2: Synchronous flow

One bounded exchange at a time: record a complete utterance, process it, speak the response, then wait for the next one. Streaming in milestone 2 makes that single exchange feel faster, it does not change the turn-based shape.

![Phase 1 - 2 pipeline](phase_1-2.svg)

### 01. A synchronous voice assistant

feat: Voice Agent in a complete synchronous flow that record the utterance, transcribe, send to the LLM, synthe
- [x] Record a complete utterance
- [x] Transcribe it
- [x] Send the transcript to the LLM which will be able to call some tools
- [x] Synthesize the response
- [x] Play it

Learn: model APIs, audio formats, input/output contracts.

### 02. Streaming LLM output and TTS

- [x] Generate response text incrementally
- [x] Synthesize complete sentences or suitable chunks as they become available

Learn: async generators, buffering, chunk boundaries, latency.

## Phase 3-5: Continuous, real-time flow

A genuinely different architecture, not just a faster version of phase 1-2: audio is captured continuously instead of push-to-talk, VAD decides where a turn starts and ends instead of a button, the user can interrupt mid-response, and the LLM's output streams straight through to audio instead of waiting for a complete reply.

> 2. What's missing from the output half, concretely, mapped to the actual code: the diagram currently shows Agent Orchestrator → Tool Calls and Agent Orchestrator → Send sentences as if they're two static outputs, but the real logic is a loop with a decision in it. What's missing:
> - A decision: "model response is text or a tool call?"
> - If tool call: run it, append the result, loop back to calling the model again (the edge that's actually missing, Tool Calls currently has no arrow back to Agent Orchestrator)
> - If text: chunk into sentences, send each one to TTS as it's ready, and once the stream ends, append the full response to history, that's the actual end of the turn
> - The consecutive-failure counter is a decision point too: "tools failed again? give up with a fallback, or keep retrying?"
> 
> So yes, there's a real loop and at least two more decision diamonds hiding in what's currently drawn as a straight line. Whether it's worth drawing that level of detail here depends on what this diagram is for, if it's meant to show "how does one turn actually execute," it should include the loop; if it's meant to stay at the same altitude as the rest of this diagram (components and their connections, not full control flow), leaving it as-is is a legitimate choice, just an inconsistent one next to the VAD side, which does go into that level of detail.
> 
> 3. On cancellation: agreed, "the agent cancels itself" isn't the right model, and here's why. Audio Capture/VAD's whole job is reporting speech/silence, it shouldn't need to know anything about whether the agent is busy to do that correctly, that would couple two things that don't need to know about each other. And the agent being mid-turn has no way to interrupt itself, something external has to happen to it.
> 
> The cleaner shape: a third piece, sitting above both, a supervisor that holds a reference to whatever task is currently running the agent-plus-TTS-plus-playback pipeline for the in-progress turn. VAD's job stays exactly what it is now, just reporting "speech detected" and "turn over." The new piece is: if VAD reports speech starting again while the previous turn's task hasn't finished yet, that's the signal the supervisor uses to cancel that in-flight task before the new utterance's turn even begins. Audio Capture never asks "is the agent busy", it just keeps reporting what the microphone is doing; the supervisor is the only thing that connects "new speech arrived" to "cancel the old work."
> 
> This is genuinely phase 4's subject, not phase 3's, your own PROJECT.md already separates them ("task lifecycles, cancellation, concurrency, race conditions" is milestone 4, VAD and turn detection is milestone 3). Worth knowing that connection exists since VAD is the signal interruption-handling depends on, but drawing the actual cancellation logic probably belongs in a separate phase-4 diagram rather than folded into this one, same reasoning as why the output half's tool-loop might also deserve its own diagram rather than cramming every control-flow detail into one picture.

```mermaid
flowchart TD
    subgraph CAPTURE["Continuous capture and turn detection"]
        A[Capture audio frame] --> B{In utterance?}
        B -- No --> C{Speech in this frame?}
        C -- No --> A
        C -- Yes --> D[Start buffer, mark in utterance]
        D --> A
        B -- Yes --> E[Feed frame to STT adapter]
        E --> F{Speech in this frame?}
        F -- Yes --> G[Reset silence timer]
        G --> A
        F -- No --> H{Silence past threshold?}
        H -- No --> A
        H -- Yes --> I[Finalize: request final transcript from STT]
    end

    subgraph AGENT["Agent turn processing"]
        Start([STT: final transcript ready]) --> AppendUser[Append user message to history]
        AppendUser --> CallLLM[Call LLM - streaming response]
        CallLLM --> ReadPiece{Read next piece from stream}

        ReadPiece -- text delta --> Accumulate[Add delta to buffer and full text]
        Accumulate --> CheckSentence{Complete sentence in buffer?}
        CheckSentence -- Yes --> SendTTS[Send sentence to TTS, then Playback]
        SendTTS --> ReadPiece
        CheckSentence -- No --> ReadPiece

        ReadPiece -- tool call signaled --> RunTools[Run the requested tool call-s]
        ReadPiece -- stream exhausted, no tool call --> EndText[End of stream: final text]

        RunTools --> AnySucceeded{Any tool call succeeded?}
        AnySucceeded -- Yes --> ResetCounter[Reset consecutive-failure counter]
        ResetCounter --> CallLLM
        AnySucceeded -- No --> IncCounter[Increment consecutive-failure counter]
        IncCounter --> MaxReached{Counter at max failures?}
        MaxReached -- No --> CallLLM
        MaxReached -- Yes --> Fallback[Send fallback message to TTS, then Playback]
        Fallback --> AppendFallback[Append fallback to history]
        AppendFallback --> Done([Turn complete])

        EndText --> FlushBuffer[Flush remaining buffer to TTS, then Playback]
        FlushBuffer --> AppendFull[Append full response text to history]
        AppendFull --> Done
    end

    I --> Start
    Done --> A
  ```
    
![Phase 3 - 5 pipeline](phase_3-5.svg)

### 03. Continuous audio and VAD

VAD Flowchart
```mermaid
flowchart TD
    A[Capture audio frame] --> B{In utterance?}
    B -- No --> C{Speech in this frame?}
    C -- No --> A
    C -- Yes --> D[Start buffer, append frame, in_utterance = true]
    D --> A
    B -- Yes --> E[Append frame to buffer]
    E --> F{Speech in this frame?}
    F -- Yes --> G[Reset silence timer]
    G --> A
    F -- No --> H{Silence > threshold?}
    H -- No --> A
    H -- Yes --> I[in_utterance = false, finalize buffer]
    I --> J[Send buffer to STT Adapter]
    J --> K[STT to Agent/LLM]
```

- [ ] Keep capturing microphone audio
- [ ] Detect speech segments
- [ ] Establish turn boundaries automatically

Learn: audio frames, VAD, partial transcripts, buffering.

### 04. Interruptions and cancellation

- [ ] Let the user interrupt playback
- [ ] Cancel obsolete generation tasks
- [ ] Prevent old audio from leaking into the next turn

Learn: task lifecycles, cancellation, concurrency, race conditions.

### 05. Measure and improve

- [ ] Measure end-of-speech-to-first-audio latency
- [ ] Measure transcription quality
- [ ] Measure model speed
- [ ] Measure interruption response time
- [ ] Add structured logs
- [ ] Add automated tests

Learn: observability, profiling, latency budgets, reliability.

See `DESIGN.md` for the rationale and decisions behind these milestones.
