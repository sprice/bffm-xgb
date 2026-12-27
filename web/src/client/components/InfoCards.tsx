export function InfoCards({ isImago = false }: { isImago?: boolean }) {
  return (
    <>
      <div className="bg-surface border border-border rounded-lg p-5 sm:p-6 shadow-sm">
        <h3 className="font-display text-lg font-semibold text-text mb-4">
          About the Big Five
        </h3>

        <blockquote className="border-l-2 border-primary/40 pl-4 mb-4">
          <p className="text-base text-text-muted italic leading-relaxed">
            "[The] five-factor model underlies most contemporary personality
            research, and the model has been described as one of the major
            breakthroughs of quantitative behavioural science. The five-factor
            structure has been confirmed by many subsequent studies across
            cultures and languages, which have replicated the original model and
            reported largely similar factors."
          </p>
          <footer className="mt-2 text-sm text-text-muted">
            —{" "}
            <a
              href="https://en.wikipedia.org/wiki/Big_Five_personality_traits"
              target="_blank"
              rel="noopener noreferrer"
              className="text-primary hover:underline"
            >
              Wikipedia: Big Five personality traits
            </a>
          </footer>
        </blockquote>

        <p className="text-base text-text-muted leading-relaxed">
          The questions come from the{" "}
          <a
            href="https://ipip.ori.org/"
            target="_blank"
            rel="noopener noreferrer"
            className="text-primary font-medium hover:underline"
          >
            International Personality Item Pool
          </a>{" "}
          (IPIP), a public domain collection of personality questions used by
          researchers around the world.
        </p>
      </div>

      <div className="bg-surface border border-border rounded-lg p-5 sm:p-6 shadow-sm">
        <h3 className="font-display text-lg font-semibold text-text mb-4">
          How it works
        </h3>

        <p className="text-base text-text-muted leading-relaxed">
          {isImago ? (
            <>
              This assessment uses Imago by{" "}
              <a href="https://superfive.co" className="text-primary font-medium hover:underline">
                Superfive
              </a>
              .
            </>
          ) : (
            "This assessment uses a model from the BFFM-XGB research project."
          )}
        </p>

        <p className="text-base text-text-muted leading-relaxed mt-3">
          The Mini-IPIP asks four questions per trait. XGBoost uses all 20
          answers to estimate how you would score on the 50-item questionnaire.
          We report Emotional Stability, so a higher score means less tendency
          toward negative emotions.
        </p>

        <p className="text-sm text-text-muted leading-relaxed mt-3">
          The ranges describe uncertainty about the answers you skipped.
          They apply to individual scores. Your answers could change if you
          took the questionnaire again.
        </p>

        <p className="text-base text-text-muted leading-relaxed mt-3">
          The training code and this website are on{" "}
          <a
            href="https://github.com/sprice/bffm-xgb"
            target="_blank"
            rel="noopener noreferrer"
            className="text-primary font-medium hover:underline"
          >
            GitHub
          </a>
          . The earlier model is on{" "}
          <a
            href="https://huggingface.co/shawnprice/bffm-xgb"
            target="_blank"
            rel="noopener noreferrer"
            className="text-primary font-medium hover:underline"
          >
            Hugging Face
          </a>
          .
        </p>
      </div>
    </>
  );
}
