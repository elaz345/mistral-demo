"""CSS for the Streamlit app. Neutral light design with a green accent (no client branding)."""

GREEN = "#1F7A55"
GREEN_DARK = "#145A3E"
GREEN_TINT = "#E6F2EC"

CSS = f"""
<style>
.block-container {{ padding-top: 2.2rem; max-width: 1200px; }}

/* Customer view: the phone frame */
.st-key-phone {{
  max-width: 390px; margin: 0 auto; padding: 14px 14px 10px;
  border: 1px solid #CFCFCF; border-radius: 30px; background: #FFFFFF;
}}
.phone-header {{
  display: flex; align-items: center; gap: 10px;
  padding: 2px 2px 10px; border-bottom: 1px solid #E5E5E5; margin-bottom: 6px;
}}
.phone-avatar {{
  width: 34px; height: 34px; border-radius: 50%; background: {GREEN_TINT};
  color: {GREEN}; display: flex; align-items: center; justify-content: center;
  font-weight: 600; font-size: 14px;
}}
.phone-title {{ font-size: 15px; font-weight: 600; line-height: 1.2; }}
.phone-subtitle {{ font-size: 11.5px; color: #6B6B6B; }}
.powered {{ margin-left: auto; font-size: 11px; color: #8A8A8A; }}

/* Chat bubbles */
.chat {{ display: flex; flex-direction: column; gap: 8px; padding: 6px 0; }}
.bubble {{ padding: 8px 12px; font-size: 14.5px; line-height: 1.45; max-width: 85%;
           overflow-wrap: anywhere; }}
.bubble.customer {{ align-self: flex-end; background: {GREEN}; color: #FFFFFF;
                    border-radius: 16px 16px 4px 16px; }}
.bubble.assistant {{ align-self: flex-start; background: #F1F1EF; color: #1F1F1F;
                     border-radius: 16px 16px 16px 4px; }}
.bubble.tap {{ align-self: flex-end; background: {GREEN_TINT}; color: {GREEN_DARK};
               border-radius: 12px; font-size: 13px; }}
.bubble.typing {{ display: inline-flex; gap: 4px; padding: 11px 14px; width: fit-content; }}
.bubble.typing span {{ width: 6px; height: 6px; border-radius: 50%; background: #9A9A9A;
                       animation: typing 1.2s infinite ease-in-out; }}
.bubble.typing span:nth-child(2) {{ animation-delay: 0.2s; }}
.bubble.typing span:nth-child(3) {{ animation-delay: 0.4s; }}
@keyframes typing {{ 0%, 60%, 100% {{ opacity: 0.3; transform: translateY(0); }}
                    30% {{ opacity: 1; transform: translateY(-3px); }} }}
.empty-chat {{ color: #8A8A8A; font-size: 13.5px; text-align: center; padding: 28px 8px; }}

/* Confirmation sheet */
[class*="st-key-sheet_"] {{ background: #FAFAF9; border: 1px solid #E5E5E5; border-radius: 16px;
                 padding: 12px 14px; }}
.sheet-title {{ font-size: 15px; font-weight: 600; }}
.sheet-text {{ font-size: 13px; color: #6B6B6B; margin-top: 2px; }}
.sms {{ font-size: 12.5px; background: {GREEN_TINT}; color: {GREEN_DARK};
        border-radius: 10px; padding: 6px 10px; }}

/* Small pill buttons for quick replies and choices */
.st-key-quick button, .st-key-choices button, .st-key-eng_choices button {{
  border-radius: 999px; padding: 2px 12px; min-height: 0; font-size: 13px;
}}
.under-phone {{ text-align: center; font-size: 12px; color: #6B6B6B; margin-top: 8px; }}

/* Engineer view */
.eng-header {{ display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap;
               border-bottom: 1px solid #E5E5E5; padding-bottom: 8px; margin-bottom: 6px; }}
.eng-title {{ font-size: 17px; font-weight: 600; }}
.eng-sub {{ font-size: 13px; color: #6B6B6B; }}
.badge {{ font-size: 12px; background: {GREEN_TINT}; color: {GREEN_DARK};
          padding: 2px 8px; border-radius: 8px; margin-left: auto; }}
.transcript {{ display: flex; flex-direction: column; gap: 8px; font-size: 14px; }}
.transcript .who {{ font-size: 12px; color: #6B6B6B; }}
.transcript .tap-line {{ color: {GREEN}; }}
.diagram-note {{ font-size: 12.5px; color: #6B6B6B; margin-top: 4px; }}
</style>
"""
