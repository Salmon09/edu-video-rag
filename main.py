"""
╔══════════════════════════════════════════════════════════════════╗
║               Edu-VideoRAG  —  Backend Entry Point               ║
║                                                                  ║
║  Multimodal AI agent for semantic video indexing,                ║
║  spatiotemporal retrieval, and kinematic action translation      ║
║  to physical robotics chassis via ROS / Arduino bridge.          ║
╚══════════════════════════════════════════════════════════════════╝

Pipeline:
  Raw Video
    ├── Audio  → OpenAI Whisper  → Timed transcript segments
    └── Frames → YOLOv8 + CLIP   → Bounding boxes + scene vectors
          ↓
  Spatiotemporal ChromaDB Index
  (text embedding + timestamp + normalised XYZ coordinates)
          ↓
  LangChain Agent  (gpt-4o-mini)
  Custom tools: query_transcript | locate_spatial_target
          ↓
  Kinematic JSON  →  ROS Serial Bridge  →  Robot Arm Hardware
"""

# ── Standard library ───────────────────────────────────────────────
import os
import json
import time
import logging
import tempfile
from pathlib import Path
from typing import Optional

# ── Third-party ────────────────────────────────────────────────────
import cv2
import numpy as np
import torch

# OpenAI / Whisper
import openai
from openai import OpenAI

# LangChain (v0.2+ modular imports)
from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_openai_functions_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.tools import tool

# Vector store
import chromadb
from chromadb.config import Settings as ChromaSettings

# Object detection (YOLOv8 via ultralytics)
from ultralytics import YOLO

# ROS serial bridge (optional — gracefully disabled if ROS not present)
try:
    import serial
    ROS_SERIAL_AVAILABLE = True
except ImportError:
    ROS_SERIAL_AVAILABLE = False

# ── Logging ────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("edu_videorag")


# ══════════════════════════════════════════════════════════════════
# 0.  CONFIGURATION
# ══════════════════════════════════════════════════════════════════

class Config:
    """Central configuration.  Override via environment variables."""

    # OpenAI
    OPENAI_API_KEY: str       = os.getenv("OPENAI_API_KEY", "")
    WHISPER_MODEL: str        = "whisper-1"
    LLM_MODEL: str            = "gpt-4o-mini"
    EMBEDDING_MODEL: str      = "text-embedding-3-small"

    # Frame extraction
    FRAME_INTERVAL_SEC: float = 1.0          # 1 keyframe per second
    FRAME_WIDTH: int          = 640          # resize before encoding

    # YOLOv8
    YOLO_MODEL: str           = "yolov8n.pt" # nano — swap to yolov8m for accuracy
    YOLO_CONF_THRESHOLD: float = 0.40

    # ChromaDB
    CHROMA_PERSIST_DIR: str   = "./chroma_store"
    COLLECTION_NAME: str      = "edu_videorag_index"

    # Robot hardware
    ROBOT_SERIAL_PORT: str    = os.getenv("ROBOT_SERIAL_PORT", "/dev/ttyUSB0")
    ROBOT_BAUD_RATE: int      = 115200
    ROBOT_DRY_RUN: bool       = os.getenv("ROBOT_DRY_RUN", "true").lower() == "true"


# ══════════════════════════════════════════════════════════════════
# 1.  INGESTION LAYER
#     Phase 1: slice video → audio transcript + keyframes
# ══════════════════════════════════════════════════════════════════

class VideoIngestionPipeline:
    """
    Ingests an educational video file and returns two parallel streams:

    - timed_transcript : list of Whisper segment dicts with start/end/text
    - keyframe_data    : list of dicts with timestamp, frame_path, detections
    """

    def __init__(self, config: Config):
        self.cfg    = config
        self.client = OpenAI(api_key=config.OPENAI_API_KEY)
        self.yolo   = YOLO(config.YOLO_MODEL)
        log.info("VideoIngestionPipeline ready  (YOLO=%s)", config.YOLO_MODEL)

    # ── 1a. Audio channel ─────────────────────────────────────────

    def transcribe_audio(self, video_path: str) -> list[dict]:
        """
        Extract audio from video and send to Whisper.
        Returns Whisper segment list:
          [{id, start, end, text, tokens, temperature}, ...]
        """
        log.info("Transcribing audio: %s", video_path)

        # ffmpeg extract to temp WAV
        tmp_wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        os.system(
            f'ffmpeg -y -i "{video_path}" -vn -ar 16000 -ac 1 '
            f'-c:a pcm_s16le "{tmp_wav.name}" -loglevel quiet'
        )

        with open(tmp_wav.name, "rb") as audio_file:
            response = self.client.audio.transcriptions.create(
                model=self.cfg.WHISPER_MODEL,
                file=audio_file,
                response_format="verbose_json",
                timestamp_granularities=["segment"],
            )

        os.unlink(tmp_wav.name)
        segments = response.segments or []
        log.info("Transcription complete: %d segments", len(segments))
        return [dict(s) for s in segments]

    # ── 1b. Visual channel ────────────────────────────────────────

    def extract_keyframes(self, video_path: str) -> list[dict]:
        """
        Sample 1 frame per FRAME_INTERVAL_SEC.
        For each frame, run YOLOv8 object detection.
        Returns:
          [{timestamp, frame_array, detections: [{label, confidence, bbox_norm}]}]
        """
        log.info("Extracting keyframes: %s", video_path)
        cap    = cv2.VideoCapture(video_path)
        fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0
        step   = int(fps * self.cfg.FRAME_INTERVAL_SEC)
        frames = []
        idx    = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if idx % step == 0:
                timestamp = idx / fps
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # Resize for faster inference
                h, w = frame_rgb.shape[:2]
                scale = self.cfg.FRAME_WIDTH / w
                small = cv2.resize(frame_rgb, (self.cfg.FRAME_WIDTH, int(h * scale)))

                detections = self._run_yolo(small)

                frames.append({
                    "timestamp":  round(timestamp, 3),
                    "frame":      small,          # numpy array — not persisted to disk
                    "detections": detections,
                })

            idx += 1

        cap.release()
        log.info("Keyframe extraction complete: %d frames", len(frames))
        return frames

    def _run_yolo(self, frame_rgb: np.ndarray) -> list[dict]:
        """Run YOLOv8 on a single frame.  Returns normalised bounding boxes."""
        results     = self.yolo(frame_rgb, conf=self.cfg.YOLO_CONF_THRESHOLD, verbose=False)
        detections  = []
        h, w        = frame_rgb.shape[:2]

        for box in results[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cx = round((x1 + x2) / 2 / w, 4)
            cy = round((y1 + y2) / 2 / h, 4)
            # Z approximated from bounding-box area (larger area ≈ closer)
            area = ((x2 - x1) * (y2 - y1)) / (w * h)
            cz   = round(1.0 - float(np.sqrt(area)), 4)   # proxy depth

            label = self.yolo.model.names[int(box.cls[0])]
            detections.append({
                "label":       label,
                "confidence":  round(float(box.conf[0]), 3),
                "bbox_norm":   [round(x1/w,4), round(y1/h,4), round(x2/w,4), round(y2/h,4)],
                "center_xyz":  [cx, cy, cz],
            })

        return detections

    # ── 1c. Full pipeline ─────────────────────────────────────────

    def ingest(self, video_path: str) -> dict:
        """Run both channels and return merged ingestion payload."""
        transcript = self.transcribe_audio(video_path)
        keyframes  = self.extract_keyframes(video_path)
        return {"transcript": transcript, "keyframes": keyframes}


# ══════════════════════════════════════════════════════════════════
# 2.  VECTOR ALIGNMENT LAYER
#     Phase 2: embed + store in ChromaDB with spatiotemporal metadata
# ══════════════════════════════════════════════════════════════════

class SpatiotemporalIndex:
    """
    Stores and retrieves multimodal document chunks.

    Each chunk carries:
      - text embedding of the transcript segment
      - metadata: timestamp_seconds, spatial_targets (list of object + xyz)
    """

    def __init__(self, config: Config):
        self.cfg    = config
        self.client = OpenAI(api_key=config.OPENAI_API_KEY)

        chroma_client = chromadb.PersistentClient(
            path=config.CHROMA_PERSIST_DIR,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.collection = chroma_client.get_or_create_collection(
            name=config.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        log.info(
            "ChromaDB ready  (collection=%s, docs=%d)",
            config.COLLECTION_NAME,
            self.collection.count(),
        )

    def _embed(self, texts: list[str]) -> list[list[float]]:
        """Batch-embed texts via OpenAI embeddings endpoint."""
        response = self.client.embeddings.create(
            model=self.cfg.EMBEDDING_MODEL,
            input=texts,
        )
        return [item.embedding for item in response.data]

    def _align_spatial(
        self,
        timestamp: float,
        keyframes: list[dict],
    ) -> list[dict]:
        """
        Given a transcript segment timestamp, find the nearest keyframe
        and return its detected objects as spatial_targets.
        """
        if not keyframes:
            return []

        nearest = min(keyframes, key=lambda f: abs(f["timestamp"] - timestamp))
        return [
            {
                "object":            det["label"],
                "normalized_center": det["center_xyz"],
                "confidence":        det["confidence"],
            }
            for det in nearest["detections"]
        ]

    def build_index(self, ingestion_payload: dict) -> int:
        """
        Embed all transcript segments and upsert into ChromaDB.
        Returns the number of chunks stored.
        """
        transcript = ingestion_payload["transcript"]
        keyframes  = ingestion_payload["keyframes"]

        if not transcript:
            log.warning("Empty transcript — nothing to index.")
            return 0

        texts, ids, metadatas = [], [], []

        for seg in transcript:
            text = seg.get("text", "").strip()
            if not text:
                continue

            ts      = float(seg.get("start", 0.0))
            spatial = self._align_spatial(ts, keyframes)

            ids.append(f"seg_{seg.get('id', len(ids))}")
            texts.append(text)
            metadatas.append({
                "timestamp_seconds": ts,
                "timestamp_end":     float(seg.get("end", ts)),
                "spatial_targets":   json.dumps(spatial),   # ChromaDB requires str
                "text_preview":      text[:120],
            })

        embeddings = self._embed(texts)

        self.collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )

        log.info("Index built: %d chunks stored", len(ids))
        return len(ids)

    def query(self, query_text: str, n_results: int = 5) -> list[dict]:
        """
        Semantic search.  Returns top-n chunks with text + metadata.
        """
        query_embedding = self._embed([query_text])[0]
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        hits = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            spatial = json.loads(meta.get("spatial_targets", "[]"))
            hits.append({
                "text":              doc,
                "timestamp_seconds": meta["timestamp_seconds"],
                "spatial_targets":   spatial,
                "similarity_score":  round(1.0 - dist, 4),
            })

        return hits


# ══════════════════════════════════════════════════════════════════
# 3.  AGENT LAYER
#     Phase 3: LangChain tools + GPT-4o-mini orchestration
# ══════════════════════════════════════════════════════════════════

# Module-level index reference (set before agent tools are called)
_active_index: Optional[SpatiotemporalIndex] = None


@tool
def query_transcript(query: str) -> str:
    """
    Semantic search over the indexed video transcript.
    Use this tool when you need to find WHAT the instructor said
    about a topic, procedure, or component name.

    Args:
        query: Natural-language question about the video content.

    Returns:
        JSON string containing matching transcript passages
        with their timestamps.
    """
    if _active_index is None:
        return json.dumps({"error": "Index not initialised."})

    hits = _active_index.query(query, n_results=4)
    results = [
        {
            "text":      h["text"],
            "timestamp": h["timestamp_seconds"],
            "score":     h["similarity_score"],
        }
        for h in hits
    ]
    return json.dumps(results, indent=2)


@tool
def locate_spatial_target(query: str) -> str:
    """
    Retrieves the normalised 3-D coordinates [X, Y, Z] of physical
    objects mentioned in the query from the spatiotemporal index.
    Use this tool when you need WHERE something is in the workspace.

    Args:
        query: Description of the object or action target.

    Returns:
        JSON string with object labels and their XYZ coordinates,
        aligned to the nearest video timestamp.
    """
    if _active_index is None:
        return json.dumps({"error": "Index not initialised."})

    hits = _active_index.query(query, n_results=3)
    spatial_results = []

    for h in hits:
        for target in h.get("spatial_targets", []):
            spatial_results.append({
                "object":    target["object"],
                "xyz":       target["normalized_center"],
                "timestamp": h["timestamp_seconds"],
                "score":     h["similarity_score"],
            })

    # De-duplicate by object label (keep highest-score entry)
    seen, unique = set(), []
    for item in sorted(spatial_results, key=lambda x: -x["score"]):
        if item["object"] not in seen:
            seen.add(item["object"])
            unique.append(item)

    return json.dumps(unique, indent=2)


AGENT_SYSTEM_PROMPT = """You are the Edu-VideoRAG kinematic compiler.

Your job:
1. Use `query_transcript` to understand the instructional context.
2. Use `locate_spatial_target` to retrieve object coordinates.
3. Synthesize your findings and respond ONLY with a valid JSON
   robot_execution_block — no prose, no markdown fences.

Output schema (strict):
{
  "type": "robot_execution_block",
  "source_timestamp": <float — seconds into video>,
  "action_sequence": [
    {
      "step": <int>,
      "action": "<MOVE_TO_COORDINATES | GRIPPER_ACTUATE | JOINT_ROTATE | WAIT>",
      "target_xyz": [<x>, <y>, <z>],      // omit if not MOVE_TO_COORDINATES
      "tolerance": 0.01,
      "velocity_scale": 0.5
    }
  ],
  "context_summary": "<one sentence describing what the video says to do>"
}
"""


class EduVideoRAGAgent:
    """LangChain agent that converts natural-language queries into
    kinematic execution blocks for the robot arm."""

    def __init__(self, config: Config, index: SpatiotemporalIndex):
        global _active_index
        _active_index = index

        llm = ChatOpenAI(
            model=config.LLM_MODEL,
            temperature=0,
            api_key=config.OPENAI_API_KEY,
        )

        prompt = ChatPromptTemplate.from_messages([
            ("system", AGENT_SYSTEM_PROMPT),
            MessagesPlaceholder("chat_history", optional=True),
            ("human", "{input}"),
            MessagesPlaceholder("agent_scratchpad"),
        ])

        agent = create_openai_functions_agent(
            llm=llm,
            tools=[query_transcript, locate_spatial_target],
            prompt=prompt,
        )

        self.executor = AgentExecutor(
            agent=agent,
            tools=[query_transcript, locate_spatial_target],
            verbose=True,
            max_iterations=6,
            handle_parsing_errors=True,
        )
        log.info("EduVideoRAGAgent ready  (LLM=%s)", config.LLM_MODEL)

    def run(self, instruction: str) -> dict:
        """
        Execute a natural-language instruction.
        Returns the parsed robot_execution_block dict.
        """
        log.info("Agent query: %s", instruction)
        response = self.executor.invoke({"input": instruction})
        raw_output = response.get("output", "{}")

        try:
            block = json.loads(raw_output)
        except json.JSONDecodeError:
            # Best-effort: extract JSON substring
            start = raw_output.find("{")
            end   = raw_output.rfind("}") + 1
            block = json.loads(raw_output[start:end]) if start != -1 else {}

        log.info("Kinematic block generated  (steps=%d)", len(block.get("action_sequence", [])))
        return block


# ══════════════════════════════════════════════════════════════════
# 4.  ROBOT BRIDGE LAYER
#     Phase 4: dispatch kinematic JSON to hardware over serial
# ══════════════════════════════════════════════════════════════════

class RobotBridge:
    """
    Serialises robot_execution_block JSON to the ROS / Arduino
    controller over a serial port.

    In dry-run mode (default) the commands are logged but not sent,
    allowing safe testing without connected hardware.
    """

    def __init__(self, config: Config):
        self.cfg       = config
        self.dry_run   = config.ROBOT_DRY_RUN
        self._serial   = None

        if not self.dry_run:
            if not ROS_SERIAL_AVAILABLE:
                raise RuntimeError(
                    "pyserial not installed.  Run: pip install pyserial"
                )
            self._serial = serial.Serial(
                port=config.ROBOT_SERIAL_PORT,
                baudrate=config.ROBOT_BAUD_RATE,
                timeout=2.0,
            )
            log.info("Serial port open: %s @ %d baud", config.ROBOT_SERIAL_PORT, config.ROBOT_BAUD_RATE)
        else:
            log.info("RobotBridge in DRY-RUN mode — no hardware commands will be sent.")

    def dispatch(self, execution_block: dict) -> bool:
        """
        Send a kinematic execution block to the robot controller.

        Returns True on success (or dry-run), False on error.
        """
        if not execution_block or execution_block.get("type") != "robot_execution_block":
            log.error("Invalid execution block — dispatch aborted.")
            return False

        payload = json.dumps(execution_block, separators=(",", ":")) + "\n"

        if self.dry_run:
            log.info("── DRY-RUN dispatch ──────────────────────────────")
            for step in execution_block.get("action_sequence", []):
                log.info(
                    "  Step %d | %-22s | xyz=%s",
                    step.get("step", "?"),
                    step.get("action", "UNKNOWN"),
                    step.get("target_xyz", "N/A"),
                )
            log.info("  Context: %s", execution_block.get("context_summary", ""))
            log.info("─────────────────────────────────────────────────")
            return True

        # Live dispatch
        try:
            self._serial.write(payload.encode("utf-8"))
            self._serial.flush()

            # Wait for controller ACK (simple newline-terminated protocol)
            ack = self._serial.readline().decode("utf-8").strip()
            if ack.startswith("ACK"):
                log.info("Robot ACK received: %s", ack)
                return True
            else:
                log.warning("Unexpected controller response: %s", ack)
                return False

        except serial.SerialException as exc:
            log.error("Serial dispatch error: %s", exc)
            return False

    def close(self):
        if self._serial and self._serial.is_open:
            self._serial.close()
            log.info("Serial port closed.")


# ══════════════════════════════════════════════════════════════════
# 5.  ORCHESTRATOR  (wires all four phases together)
# ══════════════════════════════════════════════════════════════════

class EduVideoRAGSystem:
    """
    Top-level orchestrator.  Typical usage:

        system = EduVideoRAGSystem()
        system.ingest_video("lecture.mp4")
        result = system.execute("Move to the alpha calibration screw and tighten it.")
    """

    def __init__(self, config: Optional[Config] = None):
        self.cfg      = config or Config()
        self.ingestion = VideoIngestionPipeline(self.cfg)
        self.index     = SpatiotemporalIndex(self.cfg)
        self.agent     = EduVideoRAGAgent(self.cfg, self.index)
        self.bridge    = RobotBridge(self.cfg)
        log.info("EduVideoRAGSystem initialised  ✓")

    def ingest_video(self, video_path: str) -> int:
        """Ingest a video file and populate the spatiotemporal index."""
        if not Path(video_path).exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        payload   = self.ingestion.ingest(video_path)
        n_chunks  = self.index.build_index(payload)
        log.info("Ingestion complete: %d chunks indexed from %s", n_chunks, video_path)
        return n_chunks

    def execute(self, instruction: str) -> dict:
        """
        Full end-to-end pipeline:
          natural-language instruction
            → agent reasoning
            → kinematic block
            → robot dispatch
        Returns the kinematic execution block.
        """
        block   = self.agent.run(instruction)
        success = self.bridge.dispatch(block)

        block["_dispatch_success"] = success
        return block

    def query_only(self, instruction: str) -> dict:
        """Run the agent reasoning step without dispatching to hardware."""
        return self.agent.run(instruction)

    def shutdown(self):
        self.bridge.close()
        log.info("System shutdown complete.")


# ══════════════════════════════════════════════════════════════════
# 6.  CLI  ENTRY POINT
# ══════════════════════════════════════════════════════════════════

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Edu-VideoRAG — Multimodal Robotics Intelligence System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Ingest a video then issue an instruction:
  python main.py --video lecture.mp4 --instruction "Pick up the alpha screw"

  # Query only (no hardware dispatch):
  python main.py --video lecture.mp4 --instruction "Where is the torque wrench?" --query-only

  # Use an already-indexed collection:
  python main.py --instruction "Tighten the calibration bolt" --no-ingest
        """,
    )
    parser.add_argument("--video",       type=str, help="Path to input video file")
    parser.add_argument("--instruction", type=str, help="Natural-language robot instruction")
    parser.add_argument("--query-only",  action="store_true", help="Skip hardware dispatch")
    parser.add_argument("--no-ingest",   action="store_true", help="Skip video ingestion (use existing index)")
    parser.add_argument("--dry-run",     action="store_true", default=True, help="Simulate dispatch (default: on)")
    args = parser.parse_args()

    # ── Validate API key ──────────────────────────────────────────
    if not Config.OPENAI_API_KEY:
        log.error("OPENAI_API_KEY environment variable is not set.")
        return

    cfg = Config()
    cfg.ROBOT_DRY_RUN = args.dry_run

    system = EduVideoRAGSystem(cfg)

    try:
        # ── Ingestion ─────────────────────────────────────────────
        if not args.no_ingest:
            if not args.video:
                parser.error("--video is required unless --no-ingest is set.")
            n = system.ingest_video(args.video)
            print(f"\n✓ Indexed {n} transcript chunks from '{args.video}'\n")

        # ── Instruction execution ─────────────────────────────────
        if args.instruction:
            print(f"Instruction: {args.instruction}\n")

            if args.query_only:
                block = system.query_only(args.instruction)
            else:
                block = system.execute(args.instruction)

            print("\n── Kinematic Execution Block ─────────────────────────")
            print(json.dumps(block, indent=2))
            print("──────────────────────────────────────────────────────\n")

        # ── Interactive REPL ──────────────────────────────────────
        elif not args.no_ingest or not args.instruction:
            print("\nEdu-VideoRAG interactive mode  (type 'exit' to quit)\n")
            while True:
                try:
                    instruction = input("instruction > ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if instruction.lower() in ("exit", "quit", "q"):
                    break
                if not instruction:
                    continue
                block = system.execute(instruction)
                print(json.dumps(block, indent=2), "\n")

    finally:
        system.shutdown()


if __name__ == "__main__":
    main()