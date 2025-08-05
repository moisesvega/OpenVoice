import os
import torch
import gradio as gr
from zipfile import ZipFile
import langid
from openvoice import se_extractor
from openvoice.api import ToneColorConverter
from melo.api import TTS

# Configuration
device = "cuda:0" if torch.cuda.is_available() else "cpu"
ckpt_converter = 'checkpoints_v2/converter'
output_dir = 'outputs_v2'
os.makedirs(output_dir, exist_ok=True)

# Load tone color converter
tone_color_converter = ToneColorConverter(f'{ckpt_converter}/config.json', device=device)
tone_color_converter.load_ckpt(f'{ckpt_converter}/checkpoint.pth')

# Language options
LANGUAGES = {
    'English (American)': 'EN',
    'English (British)': 'EN-BR', 
    'English (Indian)': 'EN-IN',
    'English (Australian)': 'EN-AU',
    'Spanish': 'ES',
    'French': 'FR',
    'Chinese': 'ZH',
    'Japanese': 'JP',
    'Korean': 'KR'
}

def predict(text, language, reference_audio, agree):
    if not agree:
        gr.Warning("Please accept the Terms & Conditions!")
        return "Please accept the Terms & Conditions!", None, None
    
    if not text or len(text.strip()) < 2:
        gr.Warning("Please provide text input!")
        return "Please provide text input!", None, None
        
    if len(text) > 300:
        gr.Warning("Text too long! Please keep it under 300 characters.")
        return "Text too long! Please keep it under 300 characters.", None, None
    
    if not reference_audio:
        gr.Warning("Please upload a reference audio file!")
        return "Please upload a reference audio file!", None, None

    try:
        # Extract speaker embedding from reference audio
        target_se, _ = se_extractor.get_se(reference_audio, tone_color_converter, vad=True)
        
        # Initialize TTS model for selected language
        lang_code = LANGUAGES[language]
        model = TTS(language=lang_code.lower().replace('-', '_'), device=device)
        speaker_ids = model.hps.data.spk2id
        
        # Use first available speaker
        speaker_key = list(speaker_ids.keys())[0]
        speaker_id = speaker_ids[speaker_key]
        speaker_key = speaker_key.lower().replace('_', '-')
        
        # Generate base speech
        src_path = f'{output_dir}/tmp.wav'
        model.tts_to_file(text, speaker_id, src_path, speed=1.0)
        
        # Load source speaker embedding
        source_se = torch.load(f'checkpoints_v2/base_speakers/ses/{speaker_key}.pth', map_location=device)
        
        # Convert tone color
        save_path = f'{output_dir}/output.wav'
        tone_color_converter.convert(
            audio_src_path=src_path, 
            src_se=source_se, 
            tgt_se=target_se, 
            output_path=save_path,
            message="@MyShell"
        )
        
        return "✅ Voice cloning successful!", save_path, reference_audio
        
    except Exception as e:
        error_msg = f"❌ Error: {str(e)}"
        gr.Warning(error_msg)
        return error_msg, None, None

# Gradio Interface
def create_interface():
    title = "🎙️ OpenVoice V2 - Multi-lingual Voice Cloning"
    
    description = """
    Clone any voice in seconds! Upload a 10-30 second audio sample and generate speech in multiple languages.
    
    **Features:**
    - 🌍 Support for 9 languages 
    - 🎯 High-quality voice cloning
    - ⚡ Fast processing
    - 🔄 Cross-lingual voice transfer
    """
    
    article = """
    ### How to use:
    1. **Upload Reference Audio**: Record or upload 10-30 seconds of clear speech
    2. **Enter Text**: Type what you want the cloned voice to say (max 300 chars)
    3. **Select Language**: Choose output language 
    4. **Accept Terms**: Check the agreement box
    5. **Generate**: Click "Clone Voice" and wait for results!
    
    ### Tips for best results:
    - Use clear, noise-free reference audio
    - 15-30 seconds of reference audio works best
    - Avoid background music or noise
    - Speak naturally in the reference recording
    
    ---
    **Powered by [OpenVoice](https://github.com/myshell-ai/OpenVoice)** | **License**: CC-BY-NC-4.0
    """

    with gr.Blocks(title=title, theme=gr.themes.Soft()) as demo:
        gr.HTML(f"<h1 style='text-align: center; color: #2563eb;'>{title}</h1>")
        gr.Markdown(description)
        
        with gr.Row():
            with gr.Column(scale=1):
                reference_audio = gr.Audio(
                    label="🎤 Reference Audio (10-30 seconds)",
                    type="filepath",
                    info="Upload clear speech sample for voice cloning"
                )
                
                text_input = gr.Textbox(
                    label="📝 Text to Synthesize",
                    placeholder="Enter the text you want to be spoken...",
                    lines=3,
                    max_lines=5,
                    info="Max 300 characters"
                )
                
                language_dropdown = gr.Dropdown(
                    choices=list(LANGUAGES.keys()),
                    label="🌍 Output Language",
                    value="English (American)",
                    info="Select the language for generated speech"
                )
                
                agree_checkbox = gr.Checkbox(
                    label="I agree to the CC-BY-NC-4.0 license terms",
                    info="https://github.com/myshell-ai/OpenVoice/blob/main/LICENSE"
                )
                
                clone_btn = gr.Button("🚀 Clone Voice", variant="primary", size="lg")
            
            with gr.Column(scale=1):
                status_output = gr.Textbox(
                    label="📊 Status",
                    interactive=False
                )
                
                generated_audio = gr.Audio(
                    label="🔊 Generated Audio",
                    autoplay=True
                )
                
                reference_playback = gr.Audio(
                    label="📻 Reference Audio Used",
                    interactive=False
                )
        
        # Examples
        examples = [
            [
                "Hello! This is a demonstration of OpenVoice voice cloning technology.",
                "English (American)",
                "resources/demo_speaker0.mp3",
                True
            ],
            [
                "Bonjour! Ceci est une démonstration de la technologie de clonage vocal.",
                "French", 
                "resources/demo_speaker1.mp3",
                True
            ],
            [
                "¡Hola! Esta es una demostración de la tecnología de clonación de voz.",
                "Spanish",
                "resources/demo_speaker2.mp3", 
                True
            ]
        ]
        
        gr.Examples(
            examples=examples,
            inputs=[text_input, language_dropdown, reference_audio, agree_checkbox],
            outputs=[status_output, generated_audio, reference_playback],
            fn=predict,
            cache_examples=False,
            label="📋 Try These Examples"
        )
        
        # Event handlers
        clone_btn.click(
            fn=predict,
            inputs=[text_input, language_dropdown, reference_audio, agree_checkbox],
            outputs=[status_output, generated_audio, reference_playback]
        )
        
        gr.Markdown(article)
    
    return demo

if __name__ == "__main__":
    demo = create_interface()
    demo.queue(max_size=10)
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_api=False
    )