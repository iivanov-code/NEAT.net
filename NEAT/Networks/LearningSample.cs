using System;

namespace NEAT.Net.Networks
{
    /// <summary>
    /// Input and target values of one training sample
    /// </summary>
    public sealed class LearningSample
    {
        public LearningSample(Quad[] inputs, Quad[] targets)
        {
            Inputs = inputs ?? throw new ArgumentNullException(nameof(inputs));
            Targets = targets ?? throw new ArgumentNullException(nameof(targets));
        }

        public Quad[] Inputs { get; }

        public Quad[] Targets { get; }
    }
}
