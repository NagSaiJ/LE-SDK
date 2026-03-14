"""Demo usage of the Low-Energy AI SDK."""

from low_energy_sdk import LowEnergySDK, SDKConfig
from low_energy_sdk.models.simple_model import LinearModel


def main() -> None:
    config = SDKConfig(use_quantization=True, quantization_bits=8, energy_per_sec_joule=1.2)
    sdk = LowEnergySDK(config)

    model = LinearModel(weights=[0.5, -1.2, 0.8], bias=0.1)
    sdk.load_model(model)

    sdk.optimize_model()

    inputs = [
        [1.0, 0.2, -0.1],
        [0.5, -0.5, 0.3],
    ]

    result = sdk.run(inputs)
    print("Outputs:", result["outputs"])
    print("Metrics:", result["metrics"])


if __name__ == "__main__":
    main()
