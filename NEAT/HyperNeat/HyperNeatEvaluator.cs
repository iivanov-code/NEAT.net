using System;
using System.Linq;
using ANN.Net.Abstractions.Interfaces;
using NEAT.Net.Abstrations;
using NEAT.Net.Abstrations.Enums;
using NEAT.Net.Abstrations.Interfaces;

namespace NEAT.Net.HyperNeat
{
    /// <summary>
    /// HyperNEAT: the genomes are CPPNs, and every genome is scored on the network the CPPN paints onto the
    /// <see cref="Substrate"/>. Start from <see cref="Substrate.CreateCppn"/> with
    /// <see cref="Substrate.CreateCppnSettings"/>
    /// </summary>
    public abstract class HyperNeatEvaluator : Evaluator
    {
        protected HyperNeatEvaluator(IGenome initialCppn, IInnovationGenerator innovationGenerator, Substrate substrate,
                                     ushort populationSize = DefaultConstants.POPULATION_SIZE)
            : this(initialCppn, innovationGenerator, substrate, CppnSettings(populationSize))
        { }

        protected HyperNeatEvaluator(IGenome initialCppn, IInnovationGenerator innovationGenerator, Substrate substrate, NeatSettings settings)
            : base(initialCppn, innovationGenerator, settings)
        {
            Substrate = substrate ?? throw new ArgumentNullException(nameof(substrate));
            CheckCppn(initialCppn, substrate);
            MaxDegreeOfParallelism = -1;
        }

        /// <summary>
        /// Geometry of the networks. It can be replaced between generations by another one whose CPPN has the same
        /// inputs and outputs, for example a finer grid of the same space. The CPPNs keep their rules in that space, so
        /// a rule such as "connect nodes closer than 0.3" also connects the nearer neighbours of a finer grid
        /// </summary>
        public Substrate Substrate
        {
            get;
            set
            {
                ArgumentNullException.ThrowIfNull(value);
                if (field != null && (value.CppnInputCount != field.CppnInputCount || value.CppnOutputCount != field.CppnOutputCount))
                    throw new ArgumentException("The new substrate needs CPPNs with the same inputs and outputs", nameof(value));
                value.Validate();
                field = value;
            }
        }

        public override float EvaluateGenome(IGenome genome)
        {
            return EvaluateNetwork(Substrate.ToCompactNetwork(genome), genome);
        }

        /// <summary>
        /// Fitness of the substrate network built from the CPPN <paramref name="cppn"/>; must not be negative. Called
        /// from several threads at once, every call with its own network
        /// </summary>
        protected abstract float EvaluateNetwork(ICompactNetwork network, IGenome cppn);

        private static NeatSettings CppnSettings(ushort populationSize)
        {
            NeatSettings settings = Substrate.CreateCppnSettings();
            settings.PopulationSize = populationSize;
            return settings;
        }

        private static void CheckCppn(IGenome cppn, Substrate substrate)
        {
            int inputs = cppn.Nodes.Values.Count(x => x.Type == NodeType.Input);
            int outputs = cppn.Nodes.Values.Count(x => x.Type == NodeType.Output);

            if (inputs != substrate.CppnInputCount || outputs != substrate.CppnOutputCount)
                throw new ArgumentException($"The CPPN of this substrate needs {substrate.CppnInputCount} inputs and {substrate.CppnOutputCount} outputs, "
                                            + $"not {inputs} and {outputs}", nameof(cppn));
        }
    }
}
