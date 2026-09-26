class ManagerAgent:
    def __init__(self, needle_agent, summary_agent, llm, mcp):
        self.needle_agent = needle_agent
        self.summary_agent = summary_agent
        self.llm = llm
        self.mcp = mcp

    def is_relevant_query(self, query: str) -> tuple:
        """
        Use LLM to check if query is relevant to trading data.
        Returns: (is_relevant, response_message)
        """
        prompt = f"""You are a filter for a PLTR stock trading data Q&A system (November 2025).

RELEVANT queries include:
- Price questions (open, close, high, low, ranges)
- Percentage changes and trends
- Volume questions
- Date-specific queries (what happened on X date)
- Comparisons (first week vs last week, highest vs lowest)
- Statistics (average, maximum, minimum)
- Technical analysis (moving averages, trends)
- ANY question about November 2025 PLTR trading data

IRRELEVANT queries (respond with disclaimer):
- Investment advice or recommendations ("should I buy/sell?", "is it a good investment?")
- Future price predictions or forecasts ("will the price go up?", "what will happen next?")
- Financial planning or portfolio advice
- Risk assessment or recommendations
- Questions about other stocks
- Questions about other time periods (not November 2025)
- General questions unrelated to stock data

Query: "{query}"

Rules:
1. If it's a greeting (hi, hello, hey) → respond with "GREETING: [friendly response inviting them to ask about PLTR November 2025 data]"

2. If it asks for INVESTMENT ADVICE or FUTURE PREDICTIONS → respond "ADVICE: I can only analyze historical November 2025 PLTR trading data. I cannot provide investment advice, predict future prices, or make financial recommendations. I'm designed for educational analysis of past data only, not as a financial advisor or investment tool."

3. If it asks ANYTHING about PLTR November 2025 trading (prices, dates, comparisons, stats) → respond "RELEVANT"

4. If it's completely unrelated → respond "IRRELEVANT: [explain you only handle PLTR November 2025 trading data analysis]"

BE GENEROUS with historical data questions - if there's ANY connection to analyzing past trading data, mark it RELEVANT.
BE STRICT with advice/predictions - always decline and explain limitations clearly.

Response:"""

        try:
            response = self.llm.complete(prompt).text.strip()

            if response.startswith("RELEVANT"):
                return True, None

            elif response.startswith("GREETING:"):
                message = response.replace("GREETING:", "").strip()
                return False, message

            elif response.startswith("ADVICE:"):
                message = response.replace("ADVICE:", "").strip()
                return False, message

            elif response.startswith("IRRELEVANT:"):
                message = response.replace("IRRELEVANT:", "").strip()
                return False, message

            else:
                # Default to allowing the query if response format is unexpected
                return True, None

        except Exception as e:
            # If LLM fails, allow the query
            print(f"[WARN] Relevance check failed: {e}")
            return True, None

    def classify_intent(self, query: str) -> str:
        """
        Classify query intent:
        - 'summary': High-level overview questions
        - 'needle': Specific factual questions (default)
        """
        q = query.lower()

        summary_keywords = [
            "overview",
            "summarize",
            "summary",
            "high-level",
            "main topics",
            "general",
            "trend",
            "overall",
            "broad",
            "big picture",
            "in general",
            "tell me about",
        ]

        if any(k in q for k in summary_keywords):
            print(f"[Manager] Matched keyword for SUMMARY")
            return "summary"

        print(f"[Manager] No keyword match, defaulting to NEEDLE")
        return "needle"

    def route(self, query: str):
        is_relevant, message = self.is_relevant_query(query)

        if not is_relevant:
            return message, [], None

        intent = self.classify_intent(query)

        if intent == "summary":
            answer = self.summary_agent.answer(query)
            return answer, [], None

        answer, contexts, response_obj = self.needle_agent.answer(query)

        if self.mcp:
            extra = self.mcp.run(query, contexts)
            if extra:
                answer += f"\n\n{extra}"

        return answer, contexts, response_obj

    def route_stream(self, query: str):
        """
        Route query to appropriate agent with streaming response.
        Yields: (text_chunk, contexts, is_final)
        """
        # Check query relevance first
        is_relevant, response_message = self.is_relevant_query(query)

        if not is_relevant:
            # Return the custom response message
            yield response_message, [], False
            yield response_message, [], True
            return

        # Classify intent
        intent = self.classify_intent(query)

        if intent == "summary":
            print(f"[Manager] Routing to SummaryAgent")
            for chunk, is_final in self.summary_agent.answer_stream(query):
                yield chunk, [], is_final
            return

        # Default: Needle agent
        print(f"[Manager] Routing to NeedleAgent")
        for chunk, contexts, is_final in self.needle_agent.answer_stream(query):
            yield chunk, contexts, is_final
