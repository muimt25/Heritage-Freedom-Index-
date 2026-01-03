import base64
from io import BytesIO
import matplotlib.pyplot as plt

# Helper func to convert the Matplotlib Axes to base64 image for Dash
def ax_to_base64_uri(ax) -> str:
    fig = ax.get_figure() if hasattr(ax, "get_figure") else ax

    buf = BytesIO()
    fig.savefig(
        buf,
        format="png",
        dpi=250,
        bbox_inches="tight",
        pad_inches=0.2
    )
    buf.seek(0)

    encoded = base64.b64encode(buf.read()).decode("utf-8")

    plt.close(fig)  # important

    return f"data:image/png;base64,{encoded}"

