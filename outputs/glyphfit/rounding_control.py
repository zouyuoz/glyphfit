"""Use only for the paired rounding diagnostic. Regular runs use run.py."""
import renderer
import run
if __name__=='__main__':
    renderer.ROUNDED_CONTROL=True
    run.run()
