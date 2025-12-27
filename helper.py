import base64
from io import BytesIO

# Helper func to convert the Matplotlib Axes to base64 image for Dash
def ax_to_base64_uri(ax) -> str:
    # Axes to Figure
    fig = ax.get_figure() if hasattr(ax, "get_figure") else ax

    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    buf.seek(0)

    encoded = base64.b64encode(buf.read()).decode("utf-8")

    # Free memory
    try:
        fig.clf()
    except Exception:
        pass

    return f"data:image/png;base64,{encoded}"
