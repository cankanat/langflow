# Image Generation Component

Multi-provider image generation component for Langflow that supports OpenAI DALL-E and FLUX models.

## Overview

The Image Generation component allows you to generate images from text prompts using different AI models. It features a provider registry architecture that makes it easy to add new providers.

## Supported Models

- **OpenAI DALL-E 3** (`openai:gpt-image-1`)
  - Sizes: `1024x1024`, `1792x1024`, `1024x1792`
  - High-quality image generation
  - Optional quality and style parameters

- **FLUX Schnell** (`flux:flux-schnell`) via Replicate
  - Customizable width/height (typically 256-1920px)
  - Fast image generation
  - Optional negative prompts, seed, and guidance scale

## Setup

### Environment Variables

Create a `.env` file or set environment variables:

```bash
# For OpenAI models
export OPENAI_API_KEY="sk-..."

# For FLUX models (Replicate)
export FLUX_API_KEY="r8_..."
```

### Installation

The component requires additional packages depending on which provider you use:

```bash
# For OpenAI
pip install openai

# For FLUX (via Replicate)
pip install replicate
```

## Usage

### Basic Example

1. Add the **Image Generation** node to your flow from the component palette
2. Select your desired model from the dropdown
3. Enter a text prompt describing the image
4. Configure provider-specific parameters
5. Run the flow

### OpenAI Example

```
Model: openai:gpt-image-1
Prompt: "A serene mountain landscape at sunset with a lake"
OpenAI API Key: [your key or env var]
Size: 1024x1024
Number of Images: 1
```

### FLUX Example

```
Model: flux:flux-schnell
Prompt: "A futuristic city with flying cars"
FLUX API Key: [your Replicate token]
Width: 1024
Height: 768
Number of Images: 1
Negative Prompt: "blurry, low quality"
Seed: 42 (optional, for reproducibility)
```

## Output

The component returns a `Data` object with the following structure:

```json
{
  "images": ["https://..."],
  "provider": "openai:gpt-image-1",
  "raw": { /* original provider response */ },
  "content_type": "url"
}
```

Images are returned as URLs that can be:
- Displayed in the chat/output pane
- Downloaded or processed by other components
- Passed to downstream nodes in your flow

## Error Handling

### Client-Side Validation

The component validates:

- **Prompt length**:
  - OpenAI: 1-4000 characters
  - FLUX: 1-5000 characters

- **Image size** (OpenAI):
  - Must be one of: `1024x1024`, `1792x1024`, `1024x1792`

- **API keys**:
  - OpenAI key required for OpenAI models
  - FLUX key required for FLUX models

### Provider Errors

Provider-specific errors (quota exceeded, invalid parameters, network issues) are caught and returned in the data object:

```json
{
  "error": "Provider error: API quota exceeded",
  "success": false,
  "provider": "openai:gpt-image-1"
}
```

The component status will also be updated to show the error in the UI.

## Adding a New Provider

The provider registry makes it easy to add new image generation providers. Here's how to add support for a new provider (e.g., Stability AI SD3):

### 1. Implement the Provider Class

Add to `provider_registry.py`:

```python
class StabilityProvider:
    """Stability AI image generation provider."""

    name = "stability"

    def __init__(self, api_key: str, base_url: str | None = None):
        self.api_key = api_key
        self.base_url = base_url or "https://api.stability.ai"

    def generate(self, prompt: str, **kwargs) -> dict[str, Any]:
        """Generate images using Stability AI."""
        # Import SDK
        from stability_sdk import client

        # Validate inputs
        if not prompt or len(prompt) > 10000:
            raise ValueError("Prompt must be between 1-10000 characters")

        # Initialize client
        stability_client = client.StabilityInference(
            key=self.api_key,
            host=self.base_url
        )

        # Build request
        answers = stability_client.generate(
            prompt=prompt,
            width=kwargs.get("width", 1024),
            height=kwargs.get("height", 1024),
            steps=kwargs.get("steps", 30),
            cfg_scale=kwargs.get("guidance_scale", 7.0),
            samples=kwargs.get("num_images", 1),
        )

        # Extract images
        images = []
        for resp in answers:
            for artifact in resp.artifacts:
                if artifact.type == "IMAGE":
                    # Convert to base64 or save and return URL
                    images.append(artifact.base64)

        # Return normalized response
        return {
            "images": images,
            "provider": "stability:sd3",
            "raw": {"answers": answers},
            "content_type": "base64",
        }
```

### 2. Register in `get_provider` function

Update `get_provider()` in `provider_registry.py`:

```python
def get_provider(model: str, **config) -> ImageProvider:
    if model.startswith("openai:"):
        return OpenAIProvider(...)
    elif model.startswith("flux:"):
        return FluxProvider(...)
    elif model.startswith("stability:"):
        return StabilityProvider(
            api_key=config.get("stability_api_key", ""),
            base_url=config.get("stability_base_url"),
        )
    else:
        raise ValueError(f"Unknown model: {model}")
```

### 3. Update Component Inputs

Add to `image_generation.py` inputs:

```python
inputs = [
    # Existing inputs...
    DropdownInput(
        name="model",
        options=[
            "openai:gpt-image-1",
            "flux:flux-schnell",
            "stability:sd3",  # ADD THIS
        ],
        # ...
    ),
    # Add Stability-specific inputs
    SecretStrInput(
        name="stability_api_key",
        display_name="Stability API Key",
        info="Your Stability AI API key",
        required=False,
        value="STABILITY_API_KEY",
    ),
    # ...
]
```

### 4. Update Component Logic

Add validation in `generate_images()`:

```python
def generate_images(self) -> Data:
    # Validate required API key
    if self.model.startswith("stability:"):
        if not self.stability_api_key:
            raise ValueError("Stability API key is required")

    # Add to provider config
    provider_config = {
        # ...existing keys...
        "stability_api_key": self.stability_api_key,
        "stability_base_url": getattr(self, "stability_base_url", None),
    }
    # ...
```

### 5. Add Environment Variable

Document the new env var:

```bash
export STABILITY_API_KEY="sk-..."
```

### 6. Write Tests

Add tests in `test_image_generation_component.py`:

```python
@patch("stability_sdk.client.StabilityInference")
def test_stability_provider_routing(self, mock_stability, ...):
    # Test Stability provider
    pass
```

That's it! Your new provider is now integrated.

## Advanced Configuration

### Custom Base URLs

You can override the default API endpoints:

```python
# OpenAI compatible endpoint
openai_base_url: "https://api.your-proxy.com/v1"

# Custom FLUX endpoint
flux_base_url: "https://custom-flux-api.com"
```

### Reproducible Generation

Use the `seed` parameter for deterministic outputs:

```
Seed: 42
```

Running with the same seed and parameters will produce identical images.

### Quality Control (OpenAI)

OpenAI supports quality and style parameters (not exposed by default):

```python
# Can be added as advanced inputs
quality: "hd"  # or "standard"
style: "vivid"  # or "natural"
```

## Limitations

### OpenAI
- Maximum 4000 character prompts
- Limited size options (3 predefined sizes)
- No negative prompts
- 1 image per request (n=1)

### FLUX (Replicate)
- Model-specific limits on resolution
- `flux-schnell` may not support all parameters (e.g., negative prompts)
- Asynchronous generation (may take longer)

## Troubleshooting

### "Component not appearing in palette"

1. Ensure `image_generation` is in `LFX_DEV`:
   ```bash
   LFX_DEV=openai,image_generation,flux make backend
   ```

2. Check the component is exported in `__init__.py`

3. Restart the backend

### "OpenAI API key is required"

- Set the `OPENAI_API_KEY` environment variable
- Or provide the key directly in the component input

### "FLUX API key is required"

- Get a Replicate API token from https://replicate.com
- Set as `FLUX_API_KEY` or `REPLICATE_API_TOKEN`

### Import Errors

Install required packages:
```bash
pip install openai replicate
```

## Sample Flow

See `docs/static/files/image_generation_sample_flow.json` for a complete example flow demonstrating the component.

## License

Same as Langflow (MIT).
