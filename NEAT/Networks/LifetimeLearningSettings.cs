using System;

namespace NEAT.Net.Networks
{
    /// <summary>
    /// How the network of every genome is trained with backpropagation before it is scored
    /// (see <see cref="LearningNetworkEvaluator"/>)
    /// </summary>
    public class LifetimeLearningSettings
    {
        public LearningInheritance Inheritance { get; set; } = LearningInheritance.Lamarckian;

        /// <summary>
        /// Passes over the training samples; 0 scores the networks untrained
        /// </summary>
        public int Epochs { get; set; } = 10;

        /// <summary>
        /// Learning rate of every connection, in (0, 1]
        /// </summary>
        public float LearningRate { get; set; } = 0.1f;

        /// <summary>
        /// Training stops after the first epoch whose mean loss is at most this; 0 always trains for every epoch
        /// </summary>
        public float TargetLoss { get; set; }

        /// <summary>
        /// Visits the samples in a new random order in every epoch
        /// </summary>
        public bool Shuffle { get; set; } = true;

        /// <summary>
        /// Seed of the shuffled order. Every genome gets the same sequence of orders, so a genome scores the same
        /// whenever and on whichever thread it is evaluated
        /// </summary>
        public int Seed { get; set; }

        /// <summary>
        /// Throws when a setting is out of range
        /// </summary>
        public void Validate()
        {
            Check(Enum.IsDefined(Inheritance), Inheritance, nameof(Inheritance), "Unknown inheritance");
            Check(Epochs >= 0, Epochs, nameof(Epochs), "Must not be negative");
            Check(LearningRate > 0 && LearningRate <= 1, LearningRate, nameof(LearningRate), "Must be in (0, 1]");
            Check(TargetLoss >= 0 && float.IsFinite(TargetLoss), TargetLoss, nameof(TargetLoss), "Must not be negative");
        }

        /// <summary>
        /// Throws <see cref="ArgumentOutOfRangeException"/> naming the setting when <paramref name="condition"/> does not
        /// hold (also for NaN, since every comparison with NaN is false)
        /// </summary>
        private static void Check(bool condition, object value, string name, string message)
        {
            if (!condition) throw new ArgumentOutOfRangeException(name, value, message);
        }
    }
}
