class ContextManager:
    def __init__(self):
        self.memory = []

    def update(self, caption, time, location):
        self.memory.append({
            "caption": caption,
            "time": time,
            "location": location
        })

    def get_context_text(self):
        lines = []
        for e in self.memory:
            lines.append(
                f"- {e['time']} at {e['location']}: {e['caption']}"
            )
        return "\n".join(lines)
