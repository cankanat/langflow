"""Provider registry for image generation models.

This module defines the provider interface and registry for extensibility.
Adding a new provider requires:
1. Implementing the ImageProvider protocol
2. Registering in PROVIDERS dict
3. Adding model key to component dropdown options
"""

from __future__ import annotations

from typing import Any, Protocol


class ImageProvider(Protocol):
    """Protocol for image generation providers."""

    name: str

    def generate(self, prompt: str, **kwargs) -> dict[str, Any]:
        """Generate image(s) from prompt.

        Args:
            prompt: Text description for image generation
            **kwargs: Provider-specific parameters (size, num_images, negative_prompt, seed, etc.)

        Returns:
            Normalized response dict with:
            {
                "images": List[str],  # URLs or base64 strings
                "provider": str,  # e.g., "openai:gpt-image-1"
                "raw": dict,  # Original provider response
                "content_type": str,  # "url" or "base64"
            }

        Raises:
            ValueError: For validation errors
            Exception: For provider-specific errors
        """
        ...


class OpenAIProvider:
    """OpenAI DALL-E image generation provider."""

    name = "openai"

    def __init__(self, api_key: str, base_url: str | None = None):
        """Initialize OpenAI provider.

        Args:
            api_key: OpenAI API key
            base_url: Optional custom base URL
        """
        self.api_key = api_key
        self.base_url = base_url

    def generate(self, prompt: str, **kwargs) -> dict[str, Any]:
        """Generate images using OpenAI DALL-E.

        Args:
            prompt: Image description
            **kwargs: size, num_images, quality, style

        Returns:
            Normalized response dict
        """
        try:
            from openai import OpenAI
        except ImportError as e:
            msg = "OpenAI package not found. Please install it using: pip install openai"
            raise ImportError(msg) from e

        # Validate size
        size = kwargs.get("size", "1024x1024")
        valid_sizes = ["1024x1024", "1792x1024", "1024x1792"]
        if size not in valid_sizes:
            msg = f"Size must be one of {valid_sizes}"
            raise ValueError(msg)

        # Validate prompt length (OpenAI limit is 4000 chars)
        if not prompt or len(prompt) > 4000:
            msg = "Prompt must be between 1-4000 characters"
            raise ValueError(msg)

        client_kwargs = {"api_key": self.api_key}
        if self.base_url:
            client_kwargs["base_url"] = self.base_url

        client = OpenAI(**client_kwargs)

        # Build request params
        request_params = {
            "model": "dall-e-3",  # gpt-image-1 maps to dall-e-3
            "prompt": prompt,
            "size": size,
            "n": kwargs.get("num_images", 1),
        }

        # Optional params
        if "quality" in kwargs:
            request_params["quality"] = kwargs["quality"]
        if "style" in kwargs:
            request_params["style"] = kwargs["style"]

        # Call OpenAI API
        response = client.images.generate(**request_params)

        # Extract image URLs
        images = [img.url for img in response.data if img.url]

        return {
            "images": images,
            "provider": "openai:gpt-image-1",
            "raw": response.model_dump(),
            "content_type": "url",
        }


class FluxProvider:
    """FLUX image generation provider via Replicate API."""

    name = "flux"

    def __init__(self, api_key: str, base_url: str | None = None, model_id: str | None = None):
        """Initialize FLUX provider.

        Args:
            api_key: Replicate API token
            base_url: Optional custom base URL (defaults to Replicate)
            model_id: Model ID (defaults to black-forest-labs/flux-schnell)
        """
        self.api_key = api_key
        self.base_url = base_url or "https://api.replicate.com"
        self.model_id = model_id or "black-forest-labs/flux-schnell"

    def generate(self, prompt: str, **kwargs) -> dict[str, Any]:
        """Generate images using FLUX via Replicate.

        Args:
            prompt: Image description
            **kwargs: width, height, num_images, negative_prompt, seed, guidance_scale

        Returns:
            Normalized response dict
        """
        try:
            import replicate
        except ImportError as e:
            msg = "Replicate package not found. Please install it using: pip install replicate"
            raise ImportError(msg) from e

        # Validate prompt
        if not prompt or len(prompt) > 5000:
            msg = "Prompt must be between 1-5000 characters"
            raise ValueError(msg)

        # Set Replicate API token
        import os

        os.environ["REPLICATE_API_TOKEN"] = self.api_key

        # Build input params for FLUX
        input_params = {
            "prompt": prompt,
        }

        # Add optional parameters
        if "width" in kwargs:
            input_params["width"] = kwargs["width"]
        if "height" in kwargs:
            input_params["height"] = kwargs["height"]
        if "num_outputs" in kwargs:
            input_params["num_outputs"] = kwargs["num_outputs"]
        elif "num_images" in kwargs:
            input_params["num_outputs"] = kwargs["num_images"]
        if "negative_prompt" in kwargs and kwargs["negative_prompt"]:
            # Note: flux-schnell doesn't support negative prompts, but other models might
            input_params["negative_prompt"] = kwargs["negative_prompt"]
        if "seed" in kwargs and kwargs["seed"] is not None:
            input_params["seed"] = kwargs["seed"]
        if "guidance_scale" in kwargs:
            input_params["guidance_scale"] = kwargs["guidance_scale"]

        # Run model
        output = replicate.run(self.model_id, input=input_params)

        # Output is typically a list of URLs or FileOutput objects
        images = []
        if isinstance(output, list):
            for item in output:
                if isinstance(item, str):
                    images.append(item)
                elif hasattr(item, "url"):
                    images.append(item.url)
                else:
                    images.append(str(item))
        else:
            # Single output
            if isinstance(output, str):
                images.append(output)
            elif hasattr(output, "url"):
                images.append(output.url)
            else:
                images.append(str(output))

        return {
            "images": images,
            "provider": f"flux:{self.model_id}",
            "raw": {"output": images, "model": self.model_id},
            "content_type": "url",
        }


# Registry mapping model keys to provider factories
def get_provider(model: str, **config) -> ImageProvider:
    """Get provider instance for given model.

    Args:
        model: Model identifier (e.g., "openai:gpt-image-1", "flux:flux-schnell")
        **config: Provider configuration (api_key, base_url, etc.)

    Returns:
        Provider instance

    Raises:
        ValueError: If model is not registered
    """
    if model.startswith("openai:"):
        return OpenAIProvider(
            api_key=config.get("openai_api_key", ""),
            base_url=config.get("openai_base_url"),
        )
    elif model.startswith("flux:"):
        model_id = model.split(":", 1)[1] if ":" in model else "black-forest-labs/flux-schnell"
        return FluxProvider(
            api_key=config.get("flux_api_key", ""),
            base_url=config.get("flux_base_url"),
            model_id=model_id,
        )
    else:
        msg = f"Unknown model: {model}. Available models: openai:gpt-image-1, flux:flux-schnell"
        raise ValueError(msg)
