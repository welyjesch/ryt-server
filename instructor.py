class Instructor:
    def __init__(self):
        self.components = {}

    def set_component(self, name: str, content: str):
        """Set or update an instruction component."""
        self.components[name] = content

    def remove_component(self, name: str):
        """Remove an instruction component."""
        if name in self.components:
            del self.components[name]

    def get_instruction(self) -> str:
        """Stitch all components together into a single instruction string."""
        return "\n\n".join(self.components.values())
