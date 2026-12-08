using System;
using System.Collections.Generic;
using System.Linq;
using ANN.Net.Abstractions.Interfaces;
using ANN.Net.Abstractions.Optimizers;
using NEAT.Net.Abstrations;
using NEAT.Net.Abstrations.Interfaces;

namespace NEAT.Net.Networks
{
    /// <summary>
    /// Evolution combined with learning: NEAT evolves the topology and the starting weights, and the network of every
    /// genome is trained with backpropagation before it is scored. With
    /// <see cref="LearningInheritance.Lamarckian"/> the trained weights are written back into the genome, so offspring
    /// inherit what their parents learned; with <see cref="LearningInheritance.Baldwinian"/> only the fitness benefits.
    /// Override <see cref="TrainingSamples"/> to train on input and target pairs with the loss of
    /// <see cref="PhenotypeSettings.LossType"/>, or <see cref="Learn"/> for any other training
    /// </summary>
    public abstract class LearningNetworkEvaluator : Evaluator
    {
        protected LearningNetworkEvaluator(IGenome initialGenome,
                                           IInnovationGenerator innovationGenerator,
                                           ushort populationSize = DefaultConstants.POPULATION_SIZE,
                                           LifetimeLearningSettings learning = null,
                                           PhenotypeSettings phenotypeSettings = null)
            : this(initialGenome, innovationGenerator, new NeatSettings { PopulationSize = populationSize }, learning, phenotypeSettings)
        { }

        protected LearningNetworkEvaluator(IGenome initialGenome,
                                           IInnovationGenerator innovationGenerator,
                                           NeatSettings settings,
                                           LifetimeLearningSettings learning = null,
                                           PhenotypeSettings phenotypeSettings = null)
            : base(initialGenome, innovationGenerator, settings)
        {
            Learning = learning ?? new LifetimeLearningSettings();
            Learning.Validate();
            PhenotypeSettings = phenotypeSettings ?? new PhenotypeSettings();
            MaxDegreeOfParallelism = -1;
        }

        /// <summary>
        /// How the networks are trained; changes take effect from the next generation
        /// </summary>
        public LifetimeLearningSettings Learning { get; }

        public PhenotypeSettings PhenotypeSettings { get; }

        /// <summary>
        /// Samples the networks are trained on with <see cref="Learn"/>; none by default. Read from several threads at
        /// once, so they must not change while a generation is evaluated
        /// </summary>
        protected virtual IReadOnlyList<LearningSample> TrainingSamples => Array.Empty<LearningSample>();

        /// <summary>
        /// Builds the network of the genome, trains it, scores it and, with <see cref="LearningInheritance.Lamarckian"/>,
        /// writes the trained weights back into the genome (kept within <see cref="NeatSettings.MaxWeight"/>). A genome
        /// whose training diverged (a weight became infinite or NaN) keeps the weights it was born with
        /// </summary>
        public override float EvaluateGenome(IGenome genome)
        {
            ArgumentNullException.ThrowIfNull(genome);

            IGraphNetwork network = ToTrainedNetwork(genome, out LearningResult result);
            float fitness = EvaluateNetwork(network, genome, result);

            if (Learning.Inheritance == LearningInheritance.Lamarckian && !Diverged(network))
            {
                genome.ApplyWeights(network, Settings.MaxWeight);
            }

            return fitness;
        }

        /// <summary>
        /// Network of the genome trained as during its evaluation. A <see cref="LearningInheritance.Baldwinian"/> genome
        /// keeps its untrained weights, so this is the network its fitness was measured on (for example of
        /// <see cref="Evaluator.FittestGenome"/>). Training a <see cref="LearningInheritance.Lamarckian"/> genome again
        /// continues from the weights it inherited
        /// </summary>
        public IGraphNetwork ToTrainedNetwork(IGenome genome, out LearningResult result)
        {
            ArgumentNullException.ThrowIfNull(genome);

            IGraphNetwork network = genome.ToNetwork(PhenotypeSettings);
            result = Learn(network, genome);
            return network;
        }

        public override void EvaluateGenomes()
        {
            Learning.Validate();
            base.EvaluateGenomes();
        }

        /// <summary>
        /// Trains the network on <see cref="TrainingSamples"/>, one sample after the other, for
        /// <see cref="LifetimeLearningSettings.Epochs"/> epochs or until the mean loss of an epoch reaches
        /// <see cref="LifetimeLearningSettings.TargetLoss"/>. Called from several threads at once, every call with its own
        /// network; must not change shared state or use <see cref="NEATUtils.Random"/>
        /// </summary>
        protected virtual LearningResult Learn(IGraphNetwork network, IGenome genome)
        {
            ArgumentNullException.ThrowIfNull(network);

            IReadOnlyList<LearningSample> samples = TrainingSamples;
            if (samples == null || samples.Count == 0 || Learning.Epochs == 0)
            {
                return new LearningResult(0, float.NaN);
            }

            foreach (LearningRateOptimizer optimizer in network.Optimizers)
            {
                optimizer.LearningRate = Learning.LearningRate;
            }

            var order = new int[samples.Count];
            for (int i = 0; i < order.Length; i++) order[i] = i;
#pragma warning disable S2245 // a reproducible order of the samples, not security
            var random = new Random(Learning.Seed);
#pragma warning restore S2245

            float loss = float.NaN;
            int epoch = 0;
            while (epoch < Learning.Epochs)
            {
                if (Learning.Shuffle) random.Shuffle(order);

                double sum = 0;
                foreach (int index in order)
                {
                    LearningSample sample = samples[index];
                    network.Propagate(sample.Inputs);
                    sum += network.Backpropagate(sample.Targets);
                }

                epoch++;
                loss = (float)(sum / order.Length);
                if (loss <= Learning.TargetLoss) break;
            }

            return new LearningResult(epoch, loss);
        }

        private static bool Diverged(IGraphNetwork network)
        {
            return network.ConnectionWeights.Values.Any(x => !float.IsFinite(x));
        }

        /// <summary>
        /// Fitness of the trained network of <paramref name="genome"/>; must not be negative. Called from several
        /// threads at once, every call with its own network. The genome still has the weights it was born with; with
        /// <see cref="LearningInheritance.Lamarckian"/> the trained ones are written into it after this returns
        /// </summary>
        protected abstract float EvaluateNetwork(IGraphNetwork network, IGenome genome, LearningResult learning);
    }
}
