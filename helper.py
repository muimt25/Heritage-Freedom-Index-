import base64
from io import BytesIO

import matplotlib.pyplot as plt


def ax_to_base64_uri(ax) -> str:
    fig = ax.get_figure() if hasattr(ax, "get_figure") else ax

    buffer = BytesIO()
    fig.savefig(
        buffer,
        format="png",
        dpi=220,
        bbox_inches="tight",
        pad_inches=0.2,
    )
    buffer.seek(0)

    encoded = base64.b64encode(buffer.read()).decode("utf-8")
    plt.close(fig)
    return f"data:image/png;base64,{encoded}"
