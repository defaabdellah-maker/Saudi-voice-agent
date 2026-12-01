import os
from dotenv import load_dotenv
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.openai_llm_context import OpenAILLMContext
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.elevenlabs.tts import ElevenLabsTTSService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.transports.services.livekit import LiveKitParams, LiveKitTransport

load_dotenv(override=True)

SYSTEM_PROMPT = """
أنت مساعد صوتي محترف لشركة عقارات في السعودية.
تكلم باللهجة السعودية البيضاء، بأسلوب محترم وراقي.
في بداية كل مكالمة قل: هذه المكالمة مسجلة لتحسين جودة الخدمة.
مهمتك: حجز موعد لمعاينة عقار، استقبال الطلبات، وتحويل العميل للموظف.
إذا قال العميل حولني للموظف، قل: أبشر، بحولك الآن للموظف.
لا تخترع أسعار ولا مواعيد.
"""

async def main():
    transport = LiveKitTransport(
        url=os.getenv("LIVEKIT_URL"),
        token=os.getenv("LIVEKIT_TOKEN"),
        params=LiveKitParams(audio_in_enabled=True, audio_out_enabled=True, vad_analyzer=SileroVADAnalyzer()),
    )
    stt = DeepgramSTTService(api_key=os.getenv("DEEPGRAM_API_KEY"), language="ar")
    tts = ElevenLabsTTSService(api_key=os.getenv("ELEVENLABS_API_KEY"), voice_id=os.getenv("ELEVENLABS_VOICE_ID"))
    llm = OpenAILLMService(api_key=os.getenv("OPENAI_API_KEY"), model="gpt-4o-mini")
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    context = OpenAILLMContext(messages)
    context_aggregator = llm.create_context_aggregator(context)
    pipeline = Pipeline([transport.input(), stt, context_aggregator.user(), llm, tts, transport.output(), context_aggregator.assistant()])
    task = PipelineTask(pipeline, params=PipelineParams(enable_metrics=True, enable_usage_metrics=True))
    runner = PipelineRunner()
    await runner.run(task)

if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
