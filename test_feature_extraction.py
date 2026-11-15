
import torch

from network import ASFEFusion


def main():

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    model = ASFEFusion().to(device)
    model.eval()

    x1 = torch.rand(
        1, 1, 256, 256, device=device
    )

    x2 = torch.rand(
        1, 1, 256, 256, device=device
    )

    # Original mode
    with torch.no_grad():

        original_output = model(x1, x2)

        # Research mode
        research_output = model(
            x1,
            x2,
            return_features=True
        )

    # -------------------------------------------------
    # Check original output compatibility
    # -------------------------------------------------

    assert torch.is_tensor(original_output)

    assert torch.allclose(
        original_output,
        research_output["fused_image"],
        rtol=1e-4,
        atol=1e-5
    )

    print("Original output compatibility: PASSED")

    # -------------------------------------------------
    # Check multiscale representations
    # -------------------------------------------------

    expected_channels = [112, 160, 208, 256]

    for i, channels in enumerate(expected_channels):

        spatial = research_output["spatial"][i]

        frequency = research_output["frequency"][i]

        fused = research_output["fused_scales"][i]

        assert spatial.shape[1] == channels

        assert frequency.shape[1] == channels

        assert fused.shape[1] == channels * 2

        print(f"\nScale {i + 1}")

        print("Spatial:", spatial.shape)

        print("Frequency:", frequency.shape)

        print("Fused:", fused.shape)

    print("\nAll feature extraction tests passed.")


if __name__ == "__main__":
    main()
