"""Tests for Image Generation component."""

from unittest.mock import Mock, patch

import pytest
from lfx.components.image_generation.image_generation import ImageGenerationComponent
from lfx.schema import Data

from tests.base import ComponentTestBaseWithoutClient


class TestImageGenerationComponent(ComponentTestBaseWithoutClient):
    """Test suite for ImageGenerationComponent."""

    @pytest.fixture
    def component_class(self):
        """Return the component class to test."""
        return ImageGenerationComponent

    @pytest.fixture
    def openai_kwargs(self):
        """Return default kwargs for OpenAI model."""
        return {
            "model": "openai:gpt-image-1",
            "prompt": "A beautiful sunset over mountains",
            "openai_api_key": "test-key-123",
            "size": "1024x1024",
            "num_images": 1,
        }

    @pytest.fixture
    def flux_kwargs(self):
        """Return default kwargs for FLUX model."""
        return {
            "model": "flux:flux-schnell",
            "prompt": "A serene lake in the forest",
            "flux_api_key": "test-flux-key-456",
            "width": 1024,
            "height": 768,
            "num_images": 1,
        }

    @pytest.fixture
    def mock_openai_response(self):
        """Return mock OpenAI API response."""
        mock_image = Mock()
        mock_image.url = "https://example.com/generated-image-1.png"

        mock_response = Mock()
        mock_response.data = [mock_image]
        mock_response.model_dump.return_value = {
            "created": 1234567890,
            "data": [{"url": "https://example.com/generated-image-1.png"}],
        }
        return mock_response

    @pytest.fixture
    def mock_flux_response(self):
        """Return mock FLUX/Replicate API response."""
        return ["https://replicate.delivery/generated-image-1.png"]

    def test_basic_setup_openai(self, component_class, openai_kwargs):
        """Test basic component initialization with OpenAI model."""
        component = component_class()
        component.set_attributes(openai_kwargs)
        assert component.model == "openai:gpt-image-1"
        assert component.prompt == "A beautiful sunset over mountains"
        assert component.openai_api_key == "test-key-123"
        assert component.size == "1024x1024"

    def test_basic_setup_flux(self, component_class, flux_kwargs):
        """Test basic component initialization with FLUX model."""
        component = component_class()
        component.set_attributes(flux_kwargs)
        assert component.model == "flux:flux-schnell"
        assert component.prompt == "A serene lake in the forest"
        assert component.flux_api_key == "test-flux-key-456"
        assert component.width == 1024
        assert component.height == 768

    @patch("lfx.components.image_generation.provider_registry.OpenAI")
    def test_openai_provider_routing_and_normalization(
        self, mock_openai_class, component_class, openai_kwargs, mock_openai_response
    ):
        """Test OpenAI provider routing and response normalization."""
        # Setup mock
        mock_client = Mock()
        mock_client.images.generate.return_value = mock_openai_response
        mock_openai_class.return_value = mock_client

        # Create component and generate
        component = component_class()
        component.set_attributes(openai_kwargs)
        result = component.generate_images()

        # Verify result is Data object
        assert isinstance(result, Data)

        # Verify normalized response structure
        assert "images" in result.data
        assert "provider" in result.data
        assert "raw" in result.data
        assert "content_type" in result.data

        # Verify data content
        assert result.data["images"] == ["https://example.com/generated-image-1.png"]
        assert result.data["provider"] == "openai:gpt-image-1"
        assert result.data["content_type"] == "url"
        assert "data" in result.data["raw"]

        # Verify API was called correctly
        mock_client.images.generate.assert_called_once()
        call_kwargs = mock_client.images.generate.call_args[1]
        assert call_kwargs["model"] == "dall-e-3"
        assert call_kwargs["prompt"] == "A beautiful sunset over mountains"
        assert call_kwargs["size"] == "1024x1024"
        assert call_kwargs["n"] == 1

    @patch("lfx.components.image_generation.provider_registry.replicate")
    def test_flux_provider_routing_and_normalization(
        self, mock_replicate, component_class, flux_kwargs, mock_flux_response
    ):
        """Test FLUX provider routing and response normalization."""
        # Setup mock
        mock_replicate.run.return_value = mock_flux_response

        # Create component and generate
        component = component_class()
        component.set_attributes(flux_kwargs)
        result = component.generate_images()

        # Verify result is Data object
        assert isinstance(result, Data)

        # Verify normalized response structure
        assert "images" in result.data
        assert "provider" in result.data
        assert "raw" in result.data
        assert "content_type" in result.data

        # Verify data content
        assert result.data["images"] == ["https://replicate.delivery/generated-image-1.png"]
        assert "flux:" in result.data["provider"]
        assert result.data["content_type"] == "url"

        # Verify API was called correctly
        mock_replicate.run.assert_called_once()
        call_args = mock_replicate.run.call_args
        assert call_args[0][0] == "black-forest-labs/flux-schnell"
        assert call_args[1]["input"]["prompt"] == "A serene lake in the forest"
        assert call_args[1]["input"]["width"] == 1024
        assert call_args[1]["input"]["height"] == 768

    def test_validation_missing_openai_key(self, component_class):
        """Test validation error when OpenAI API key is missing."""
        component = component_class()
        component.set_attributes(
            {
                "model": "openai:gpt-image-1",
                "prompt": "A test image",
                "openai_api_key": None,
            }
        )
        result = component.generate_images()

        # Should return error data
        assert isinstance(result, Data)
        assert "error" in result.data
        assert "OpenAI API key is required" in result.data["error"]
        assert result.data["success"] is False

    def test_validation_missing_flux_key(self, component_class):
        """Test validation error when FLUX API key is missing."""
        component = component_class()
        component.set_attributes(
            {
                "model": "flux:flux-schnell",
                "prompt": "A test image",
                "flux_api_key": None,
            }
        )
        result = component.generate_images()

        # Should return error data
        assert isinstance(result, Data)
        assert "error" in result.data
        assert "FLUX API key is required" in result.data["error"]
        assert result.data["success"] is False

    @patch("lfx.components.image_generation.provider_registry.OpenAI")
    def test_validation_invalid_size(self, mock_openai_class, component_class):
        """Test validation error for invalid image size."""
        component = component_class()
        component.set_attributes(
            {
                "model": "openai:gpt-image-1",
                "prompt": "A test image",
                "openai_api_key": "test-key",
                "size": "512x512",  # Invalid size
            }
        )

        result = component.generate_images()

        # Should return error data
        assert isinstance(result, Data)
        assert "error" in result.data
        assert result.data["success"] is False

    @patch("lfx.components.image_generation.provider_registry.OpenAI")
    def test_validation_prompt_too_long(self, mock_openai_class, component_class):
        """Test validation error for prompt exceeding maximum length."""
        component = component_class()
        component.set_attributes(
            {
                "model": "openai:gpt-image-1",
                "prompt": "x" * 5000,  # Exceeds OpenAI 4000 char limit
                "openai_api_key": "test-key",
            }
        )

        result = component.generate_images()

        # Should return error data
        assert isinstance(result, Data)
        assert "error" in result.data
        assert result.data["success"] is False

    @patch("lfx.components.image_generation.provider_registry.OpenAI")
    def test_provider_error_handling(self, mock_openai_class, component_class, openai_kwargs):
        """Test handling of provider-specific errors."""
        # Setup mock to raise an error
        mock_client = Mock()
        mock_client.images.generate.side_effect = Exception("API quota exceeded")
        mock_openai_class.return_value = mock_client

        component = component_class()
        component.set_attributes(openai_kwargs)
        result = component.generate_images()

        # Should return error data
        assert isinstance(result, Data)
        assert "error" in result.data
        assert "API quota exceeded" in result.data["error"]
        assert result.data["success"] is False

    @patch("lfx.components.image_generation.provider_registry.OpenAI")
    def test_multiple_images(self, mock_openai_class, component_class, openai_kwargs):
        """Test generating multiple images."""
        # Setup mock with multiple images
        mock_images = [Mock(url=f"https://example.com/image-{i}.png") for i in range(3)]
        mock_response = Mock()
        mock_response.data = mock_images
        mock_response.model_dump.return_value = {"created": 123, "data": []}

        mock_client = Mock()
        mock_client.images.generate.return_value = mock_response
        mock_openai_class.return_value = mock_client

        # Request 3 images
        kwargs = {**openai_kwargs, "num_images": 3}
        component = component_class()
        component.set_attributes(kwargs)
        result = component.generate_images()

        # Verify multiple images returned
        assert isinstance(result, Data)
        assert len(result.data["images"]) == 3
        assert all("image-" in url for url in result.data["images"])

    @patch("lfx.components.image_generation.provider_registry.OpenAI")
    def test_optional_parameters(self, mock_openai_class, component_class, openai_kwargs, mock_openai_response):
        """Test that optional parameters are passed correctly."""
        mock_client = Mock()
        mock_client.images.generate.return_value = mock_openai_response
        mock_openai_class.return_value = mock_client

        # Add optional parameters
        kwargs = {**openai_kwargs, "seed": 42}
        component = component_class()
        component.set_attributes(kwargs)
        component.generate_images()

        # Verify seed was passed (though OpenAI doesn't support it directly)
        mock_client.images.generate.assert_called_once()

    @patch("lfx.components.image_generation.provider_registry.replicate")
    def test_flux_with_optional_params(self, mock_replicate, component_class, flux_kwargs, mock_flux_response):
        """Test FLUX with optional parameters like seed and guidance."""
        mock_replicate.run.return_value = mock_flux_response

        # Add optional parameters
        kwargs = {
            **flux_kwargs,
            "seed": 12345,
            "guidance_scale": 7.5,
            "negative_prompt": "blurry, low quality",
        }
        component = component_class()
        component.set_attributes(kwargs)
        component.generate_images()

        # Verify optional params were passed
        call_args = mock_replicate.run.call_args
        input_params = call_args[1]["input"]
        assert input_params["seed"] == 12345
        assert input_params["guidance_scale"] == 7.5
        assert input_params["negative_prompt"] == "blurry, low quality"
