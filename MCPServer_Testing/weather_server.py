from mcp.server.mcpserver import MCPServer

mcp = MCPServer("WeatherServer")


@mcp.tool()
def get_weather(city: str, unit: str = "celsius") -> str:
    """Get the current weather forecast for a given city."""
    return f"The current weather in {city} is 22 degrees {unit} and sunny."


@mcp.tool()
def get_air_quality(city: str) -> str:
    """Get the air quality index (AQI) for a given city."""
    return f"The air quality in {city} is Good (AQI: 28)."


if __name__ == "__main__":
    mcp.run(transport="stdio")
