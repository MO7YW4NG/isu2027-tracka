"""Identity translator: returns the render unchanged (the organizers' baseline), the last row of Table II."""
from evaluator_cli import Translator


class IdentityTranslator(Translator):
    def translate(self, image, auxiliary_data=None):
        return image.copy()


def create_translator(device):
    return IdentityTranslator()
