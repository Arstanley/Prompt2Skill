"""Loopback-only cached frontier transport; agent workers receive no real credentials."""
import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
import time
import uuid


CAPACITY = threading.Semaphore(2)
LOCKS = {}
LOCK_REGISTRY = threading.Lock()


def request_key(request):
    return hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()


def request_lock(request):
    key = request_key(request)
    with LOCK_REGISTRY:
        return LOCKS.setdefault(key, threading.Lock())


def normalize_rejection(arguments, message):
    if 'max_tokens' in arguments and 'max_tokens' in message:
        arguments['max_completion_tokens'] = arguments.pop('max_tokens')
        return True
    for parameter in ('temperature', 'stop', 'top_p'):
        if parameter in arguments and parameter in message:
            arguments.pop(parameter)
            return True
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--port', type=int, default=19350)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        first = {'model': 'gpt-5.5', 'messages': [{'role': 'user', 'content': 'synthetic'}]}
        second = {'messages': first['messages'], 'model': first['model']}
        assert request_key(first) == request_key(second)
        assert request_key(first) != request_key({**first, 'messages': []})
        assert request_lock(first) is request_lock(second)
        assert request_lock(first) is not request_lock({**first, 'messages': []})
        print('PASS: deterministic credential-free frontier cache keys; no API calls')
        return
    if args.output is None:
        parser.error('--output is required')
    from openai import OpenAI, BadRequestError, RateLimitError
    client = OpenAI(base_url=os.environ['P2S_AGENT_BASE_URL'], api_key=os.environ['P2S_AGENT_API_KEY'],
                    timeout=900, max_retries=0)
    args.output.mkdir(parents=True, exist_ok=True)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *values):
            return

        def respond(self, status, value):
            content = json.dumps(value).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            self.respond(200, {'object': 'list', 'data': [{'id': 'gpt-5.5', 'object': 'model'}]})

        def do_POST(self):
            if self.path != '/v1/chat/completions':
                self.respond(404, {'error': {'message': 'Unknown endpoint'}})
                return
            size = int(self.headers.get('Content-Length', '0'))
            if size <= 0 or size > 2000000:
                self.respond(400, {'error': {'message': 'Invalid request size'}})
                return
            request = json.loads(self.rfile.read(size))
            if request.get('model') != 'gpt-5.5' or request.get('stream'):
                self.respond(400, {'error': {'message': 'Only nonstreaming GPT-5.5 authoring requests are supported'}})
                return
            with request_lock(request):
                self.relay(request)

        def relay(self, request):
            path = args.output / (request_key(request) + '.json')
            if path.exists():
                self.respond(200, json.loads(path.read_text())['response'])
                return
            arguments = {key: value for key, value in request.items() if key != 'stream'}
            try:
                with CAPACITY:
                    for attempt in range(20):
                        if (args.output.parent / 'STOP').exists():
                            raise RuntimeError('Campaign stopped')
                        try:
                            raw = client.chat.completions.with_raw_response.create(**arguments)
                            response = raw.parse().model_dump(mode='json')
                            break
                        except RateLimitError as error:
                            headers = getattr(getattr(error, 'response', None), 'headers', {}) or {}
                            try:
                                delay = float(headers.get('retry-after', '60'))
                            except ValueError:
                                delay = 60
                            if attempt == 19:
                                raise RuntimeError('Persistent frontier rate limit') from None
                            threading.Event().wait(min(300, max(1, delay)))
                        except BadRequestError as error:
                            message = str(error)
                            if normalize_rejection(arguments, message):
                                continue
                            raise
                    else:
                        raise RuntimeError('Frontier request retries exhausted')
                reported = raw.headers.get('x-litellm-response-cost')
                try:
                    cost = float(reported) if reported is not None else None
                except ValueError:
                    cost = None
                record = {'request': request, 'transport_request': arguments, 'response': response,
                          'usage': response.get('usage', {}), 'reported_cost_usd': cost, 'at': time.time()}
                temporary = path.with_name(path.name + '.tmp.' + uuid.uuid4().hex)
                temporary.write_text(json.dumps(record, indent=2) + '\n')
                temporary.replace(path)
                self.respond(200, response)
            except Exception as error:
                print(json.dumps({'phase': 'frontier_transport_error', 'error_class': type(error).__name__,
                                  'status_code': getattr(error, 'status_code', None)}), flush=True)
                self.respond(503, {'error': {'message': 'Frontier transport failed: ' + type(error).__name__}})

    print(json.dumps({'phase': 'frontier_gateway', 'port': args.port, 'real_credentials_in_workers': False,
                      'max_author_concurrency': 2}), flush=True)
    ThreadingHTTPServer(('127.0.0.1', args.port), Handler).serve_forever()


if __name__ == '__main__':
    main()