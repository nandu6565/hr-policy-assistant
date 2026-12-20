"""Create the Redis client with timeouts short enough that a slow Redis can't stall a chat request."""

# redis: the redis-py client library.
import redis


def build_redis_client(url: str) -> redis.Redis:
    """Build a client from a connection URL with tight timeouts."""
    return redis.Redis.from_url(
        url,
        decode_responses=True,       # return str instead of bytes, so json.loads gets text
        socket_timeout=0.5,          # seconds to wait for a reply before treating Redis as down
        socket_connect_timeout=0.5,  # seconds to wait to connect before treating Redis as down
    )